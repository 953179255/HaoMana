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
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::io::Write;
use std::time::Instant;

mod mtp;
mod dflash;
mod hydrate;
pub use hydrate::HydrationStats;

const WG: usize = 64;
/// Default device KV/indexer cache capacity (tokens) for `GpuModel::load`.
const QSA_MAX_CTX: usize = 8192;
const QSA_MIN_CTX: usize = 256;
const QSA_MAX_CTX_LIMIT: usize = 131072;
/// Cap on the sparse-prefill indexer score buffer (device and pinned each):
/// [qsa_score_sb][qsa_score_row] f32.
const QSA_SCORE_BUF_BYTES: usize = 32 * 1024 * 1024;
/// Chunk size (slots) for the shared expert-cache overflow pool allocations.
/// Long-context KV growth releases the pool in exact byte multiples; a 16-slot
/// (26 MB) granularity rounded up 1-row pool slices into ~60 MB of slack, so
/// the pool is allocated in single-slot chunks.
const CACHE_POOL_CHUNK: usize = 1;
/// Upper bound on the split-cell decode attention slices per head.
const QSA_DEC_MAXSPLIT: usize = 512;
/// Fine-grained device timestamp tracing (HAOMANA_FINE=1): records marks for
/// layer 0 into pinned_seq[1024..] while active (usize::MAX = off).
const FINE_BASE: usize = 1024;
/// Layer profiled by HAOMANA_FINE (default 0; HAOMANA_FINE_LAYER overrides).
fn fine_layer() -> usize {
    static L: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        std::env::var("HAOMANA_FINE_LAYER")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}
/// pinned_seq slot used as the device-timestamp flag that the router-logit
/// D2H copies of a layer have landed (see `moe_layer_mt`).
const ROUTER_TS_SLOT: usize = 2040;
thread_local! {
    static QSA_PROF: Cell<bool> = Cell::new(std::env::var_os("HAOMANA_QSA_PROF").is_some());
}
thread_local! {
    static FINE: Cell<usize> = Cell::new(usize::MAX);
    /// HAOMANA_MOE_PROF: host wall time per merged-MoE phase (ns).
    static MOE_PROF: RefCell<[u64; 14]> = RefCell::new([0; 14]);
    /// HAOMANA_MOE_PROF: host wall time per prefill layer section (ns).
    /// 0 gr1, 1 gdn, 2 qsa, 3 gr2, 4 moe_pre, 5 pump, 6 moe_mt, 7 ple, 8 embed/copies.
    static PREFILL_PROF: RefCell<[u64; 9]> = RefCell::new([0; 9]);
    /// HAOMANA_PREFILL_TS: GPU timestamp trace for prefill (slot index base or
    /// usize::MAX when off). Per layer 13 marks: 0 layer start, 1 after gr1,
    /// 2 after attn, 3 after gr2, 4 after moe_pre, 5 after pump, 6 after router
    /// sync, 7 after upload bar, 8 before routed gu launch, 9 after gu launch,
    /// 10 after act launch, 11 after down launch, 12 after combine launch.
    static PREFILL_TS: Cell<usize> = Cell::new(usize::MAX);
}

const PTS_PER_LAYER: usize = 20;

#[inline]
fn pref_prof(idx: usize, ns: u64) {
    PREFILL_PROF.with(|p| {
        p.borrow_mut()[idx] += ns;
    });
}

fn pref_prof_reset() {
    PREFILL_PROF.with(|p| *p.borrow_mut() = [0; 9]);
}

fn pref_prof_print() {
    let v = PREFILL_PROF.with(|p| *p.borrow());
    eprintln!(
        "[prefill-phases] gr1={:.1} gdn={:.1} qsa={:.1} gr2={:.1} moe_pre={:.1} pump={:.1} moe_mt={:.1} ple={:.1} emb={:.1} ms",
        v[0] as f64 / 1e6,
        v[1] as f64 / 1e6,
        v[2] as f64 / 1e6,
        v[3] as f64 / 1e6,
        v[4] as f64 / 1e6,
        v[5] as f64 / 1e6,
        v[6] as f64 / 1e6,
        v[7] as f64 / 1e6,
        v[8] as f64 / 1e6,
    );
}

#[inline]
fn moe_prof(idx: usize, ns: u64) {
    MOE_PROF.with(|p| {
        p.borrow_mut()[idx] += ns;
    });
}

pub(super) fn moe_prof_reset() {
    MOE_PROF.with(|p| *p.borrow_mut() = [0; 14]);
}

pub(super) fn moe_prof_print() {
    let v = MOE_PROF.with(|p| *p.borrow());
    eprintln!(
        "[moe-prof] calls={} sync={:.2} route={:.2} resolve={:.2} upload={:.2} launch={:.2} cpu={:.2} combine={:.2} gpu_routed={:.2} gpu_comb={:.2} ms misses={}/{} hits={}/{}",
        v[7],
        v[0] as f64 / 1e6,
        v[1] as f64 / 1e6,
        v[2] as f64 / 1e6,
        v[3] as f64 / 1e6,
        v[4] as f64 / 1e6,
        v[5] as f64 / 1e6,
        v[6] as f64 / 1e6,
        v[12] as f64 / 1e6,
        v[13] as f64 / 1e6,
        v[8],
        v[9],
        v[10],
        v[11],
    );
}
/// Prompt-fill recency tracker (`prompt_fill_layer_cache`). While a prefill
/// chunk streams, records per-(layer, expert) routing with three rankings:
/// uniform count over the chunk and exponentially decayed scores with
/// half-lives 16 and 8 tokens (lazy decay: score = score * alpha^age + 1).
/// `hold` tokens before the chunk end it snapshots the three scores and then
/// counts the experts routed in the final `hold` tokens. At fill time each
/// layer picks the ranking whose top-quota set covers that holdout best (ties
/// prefer uniform). Offline route-trace simulation (dynamic LFU admission):
/// f400 7.8K first-token hit 28% -> 66%, sky530 unchanged (~83%).
struct PfRecency {
    n_exp: usize,
    m: usize,
    hold: usize,
    cnt: Vec<u32>,
    s16: Vec<f32>,
    s8: Vec<f32>,
    last16: Vec<u32>,
    last8: Vec<u32>,
    hold_cnt: Vec<u32>,
    snap_cnt: Vec<f32>,
    snap16: Vec<f32>,
    snap8: Vec<f32>,
    snap_ok: Vec<bool>,
    pow16: Vec<f32>,
    pow8: Vec<f32>,
}

fn pf_rank(scores: &[f32], n_exp: usize, quota: usize, hold: &[u32]) -> (Vec<usize>, i64) {
    let mut v: Vec<(f32, usize)> = (0..n_exp)
        .map(|e| (scores[e], e))
        .filter(|&(s, _)| s > 0.0)
        .collect();
    v.sort_unstable_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let hit: i64 = v.iter().take(quota).map(|&(_, e)| hold[e] as i64).sum();
    (v.into_iter().map(|(_, e)| e).collect(), hit)
}

impl PfRecency {
    fn new(n_layer: usize, n_exp: usize) -> Self {
        let n = n_layer * n_exp;
        PfRecency {
            n_exp,
            m: 0,
            hold: 16,
            cnt: vec![0; n],
            s16: vec![0.0; n],
            s8: vec![0.0; n],
            last16: vec![u32::MAX; n],
            last8: vec![u32::MAX; n],
            hold_cnt: vec![0; n],
            snap_cnt: vec![0.0; n],
            snap16: vec![0.0; n],
            snap8: vec![0.0; n],
            snap_ok: vec![false; n_layer],
            pow16: Vec::new(),
            pow8: Vec::new(),
        }
    }

    fn reset(&mut self, m: usize) {
        self.m = m;
        self.cnt.iter_mut().for_each(|v| *v = 0);
        self.s16.iter_mut().for_each(|v| *v = 0.0);
        self.s8.iter_mut().for_each(|v| *v = 0.0);
        self.last16.iter_mut().for_each(|v| *v = u32::MAX);
        self.last8.iter_mut().for_each(|v| *v = u32::MAX);
        self.hold_cnt.iter_mut().for_each(|v| *v = 0);
        self.snap_ok.iter_mut().for_each(|v| *v = false);
        self.pow16.resize(m + 1, 1.0);
        self.pow8.resize(m + 1, 1.0);
        for k in 1..=m {
            self.pow16[k] = self.pow16[k - 1] * 0.957_603_3f32; // 0.5^(1/16)
            self.pow8[k] = self.pow8[k - 1] * 0.917_004f32; // 0.5^(1/8)
        }
    }

    #[inline]
    fn eff(s: f32, last: u32, t_last: usize, pow: &[f32]) -> f32 {
        if last == u32::MAX {
            return 0.0;
        }
        let age = t_last.saturating_sub(last as usize);
        s * pow.get(age).copied().unwrap_or(0.0)
    }

    /// Record token `b` (0-based within the chunk) routing `sel` on `layer`.
    fn bump(&mut self, layer: usize, sel: &[usize], b: usize) {
        let m = self.m;
        if m == 0 {
            return;
        }
        let hold = self.hold.min(m / 2);
        let snap_at = m - hold;
        let base = layer * self.n_exp;
        if hold > 0 && b == snap_at {
            for e in 0..self.n_exp {
                let i = base + e;
                self.snap_cnt[i] = self.cnt[i] as f32;
                self.snap16[i] = Self::eff(self.s16[i], self.last16[i], b, &self.pow16);
                self.snap8[i] = Self::eff(self.s8[i], self.last8[i], b, &self.pow8);
            }
            self.snap_ok[layer] = true;
        }
        let b32 = b as u32;
        for &e in sel {
            if e >= self.n_exp {
                continue;
            }
            let i = base + e;
            self.cnt[i] += 1;
            let s16 = if self.last16[i] == u32::MAX {
                1.0
            } else {
                let age = (b32 - self.last16[i]) as usize;
                self.s16[i] * self.pow16.get(age).copied().unwrap_or(0.0) + 1.0
            };
            self.s16[i] = s16;
            self.last16[i] = b32;
            let s8 = if self.last8[i] == u32::MAX {
                1.0
            } else {
                let age = (b32 - self.last8[i]) as usize;
                self.s8[i] * self.pow8.get(age).copied().unwrap_or(0.0) + 1.0
            };
            self.s8[i] = s8;
            self.last8[i] = b32;
            if b >= snap_at {
                self.hold_cnt[i] += 1;
            }
        }
    }

    /// Ranked expert order for `layer` (best first, only routed experts) under
    /// the holdout-selected policy, or None when the chunk is too short.
    fn ranked(&self, layer: usize, quota: usize) -> Option<Vec<usize>> {
        let m = self.m;
        let hold = self.hold.min(m / 2);
        if hold == 0 || m < 2 * hold || !self.snap_ok[layer] {
            return None;
        }
        let base = layer * self.n_exp;
        let n = self.n_exp;
        let t_last = m - 1;
        let snap_t = m - hold;
        let mut full: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let mut snap: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for e in 0..n {
            let i = base + e;
            full[0][e] = self.cnt[i] as f32;
            full[1][e] = Self::eff(self.s16[i], self.last16[i], t_last, &self.pow16);
            full[2][e] = Self::eff(self.s8[i], self.last8[i], t_last, &self.pow8);
            snap[0][e] = self.snap_cnt[i];
            snap[1][e] = Self::eff(self.snap16[i], self.last16[i], snap_t, &self.pow16);
            snap[2][e] = Self::eff(self.snap8[i], self.last8[i], snap_t, &self.pow8);
        }
        let hold = &self.hold_cnt[base..base + n];
        // Uniform is the baseline; a short-recency policy must beat it by a
        // clear margin on the holdout (hold tokens * topk draws) before it is
        // chosen. Repetitive prompts are already covered by their long-run
        // frequency (sky530 stays on uniform); diverse long prompts switch to
        // hl8/hl16 (f400 7.8K first-token hit 28% -> 65%).
        let (_, uni_hit) = pf_rank(&snap[0], n, quota, hold);
        let mut best = 0usize;
        let mut best_hit = uni_hit + 8;
        for pi in 1..3 {
            let (_, hit) = pf_rank(&snap[pi], n, quota, hold);
            if hit > best_hit {
                best_hit = hit;
                best = pi;
            }
        }
        let (order, _) = pf_rank(&full[best], n, quota, hold);
        Some(order)
    }
}

#[inline]
/// Windows process memory snapshot (working set, commit/private, peak working
/// set), used by `HAOMANA_MEM_PROF=1` diagnostics and working-set trimming.
#[cfg(windows)]
fn proc_mem_bytes() -> Option<(u64, u64, u64)> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }
    unsafe {
        let mut c: ProcessMemoryCounters = std::mem::zeroed();
        c.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0 {
            Some((
                c.working_set_size as u64,
                c.pagefile_usage as u64,
                c.peak_working_set_size as u64,
            ))
        } else {
            None
        }
    }
}

/// Ask Windows to trim this process's working set (file-backed mmap pages go
/// to the standby list; they stay cached and re-fault cheaply on next use).
#[cfg(windows)]
fn trim_working_set() {
    #[link(name = "kernel32")]
    extern "system" {
        fn SetProcessWorkingSetSize(
            process: *mut core::ffi::c_void,
            min: usize,
            max: usize,
        ) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }
    unsafe {
        SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}

/// Truthy env flag for module-level helpers (same semantics as load_inner's
/// local `env_flag` closure: unset = false).
fn env_on(name: &str) -> bool {
    std::env::var(name)
        .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
        .unwrap_or(false)
}

fn mem_prof(tag: &str) {
    if std::env::var_os("HAOMANA_MEM_PROF").is_none() {
        return;
    }
    #[cfg(windows)]
    if let Some((ws, pf, pws)) = proc_mem_bytes() {
        eprintln!(
            "[mem-prof] {tag}: ws={:.2}GiB commit={:.2}GiB peak_ws={:.2}GiB",
            ws as f64 / 1073741824.0,
            pf as f64 / 1073741824.0,
            pws as f64 / 1073741824.0
        );
    }
    #[cfg(not(windows))]
    let _ = tag;
}

fn fine_active() -> bool {
    FINE.with(|c| c.get() != usize::MAX)
}

thread_local! {
    /// HAOMANA_MISS_PROF: per verify-window row miss/hit counters, reset per
    /// verify round. Layout per row b (0..4): [b*3]=misses, [b*3+1]=unused,
    /// [b*3+2]=hits; 12=layers with anchor misses, 13=layers with draft misses,
    /// 14=miss experts shared by anchor and a draft row, 15=layers counted.
    static MISS_PROF: RefCell<[u64; 16]> = RefCell::new([0; 16]);
    /// HAOMANA_MISS_PROF: per-layer (anchor_miss, draft_miss) for this verify.
    static MISS_LAYERS: RefCell<Vec<(u16, u16)>> = RefCell::new(Vec::new());
}

pub(super) fn miss_prof_reset() {
    MISS_PROF.with(|p| *p.borrow_mut() = [0; 16]);
    MISS_LAYERS.with(|l| l.borrow_mut().clear());
}

/// Record one layer's routed-expert misses for a speculative verify window.
#[inline]
pub(super) fn miss_prof_layer(layer: usize, m: usize, topk: usize, misses: &[Vec<(usize, f32)>]) {
    if std::env::var_os("HAOMANA_MISS_PROF").is_none() {
        return;
    }
    let anchor_m = misses.first().map(|v| v.len()).unwrap_or(0);
    let draft_m: usize = misses.iter().skip(1).map(|v| v.len()).sum();
    MISS_PROF.with(|p| {
        let mut v = p.borrow_mut();
        for b in 0..m.min(4) {
            v[b * 3] += misses[b].len() as u64;
            v[b * 3 + 2] += (topk.saturating_sub(misses[b].len())) as u64;
        }
        if anchor_m > 0 {
            v[12] += 1;
        }
        if draft_m > 0 {
            v[13] += 1;
        }
        if m > 1 {
            for &(e, _) in misses[0].iter() {
                if misses[1..].iter().any(|x| x.iter().any(|&(e2, _)| e2 == e)) {
                    v[14] += 1;
                }
            }
        }
        v[15] += 1;
    });
    MISS_LAYERS.with(|l| {
        let mut l = l.borrow_mut();
        if l.len() <= layer {
            l.resize(layer + 1, (0, 0));
        }
        l[layer].0 += anchor_m as u16;
        l[layer].1 += draft_m as u16;
    });
}

/// Print (and leave reset for the next round) the verify window's miss profile.
pub(super) fn miss_prof_print(pos0: usize, m: usize) {
    if std::env::var_os("HAOMANA_MISS_PROF").is_none() {
        return;
    }
    MISS_PROF.with(|p| {
        let v = p.borrow();
        let rows: Vec<String> = (0..m.min(4))
            .map(|b| format!("r{b}={}/{}", v[b * 3], v[b * 3] + v[b * 3 + 2]))
            .collect();
        eprintln!(
            "[miss-prof] pos={pos0} m={m} {} shared={} layers(anchor={}/draft={}/{})",
            rows.join(" "),
            v[14],
            v[12],
            v[13],
            v[15]
        );
    });
    if std::env::var_os("HAOMANA_MISS_LAYERS").is_some() {
        MISS_LAYERS.with(|l| {
            let l = l.borrow();
            let a: Vec<String> = l.iter().map(|x| x.0.to_string()).collect();
            let d: Vec<String> = l.iter().map(|x| x.1.to_string()).collect();
            eprintln!("[miss-layers] anchor=[{}] draft=[{}]", a.join(","), d.join(","));
        });
    }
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

/// Maximum number of admitted experts the staging pump moves per layer during
/// the GPU dense window (ping-pong pinned buffer has 2 * PUMP_MAX slots).
const PUMP_MAX: usize = 8;
const LRU_NIL: u32 = u32::MAX;

/// Wrapper to let a captured set of disjoint output pointers cross rayon's
/// `Sync` bound (each parallel task writes a distinct index range).
struct SyncPtrs<T>(Vec<*mut T>);
unsafe impl<T> Send for SyncPtrs<T> {}
unsafe impl<T> Sync for SyncPtrs<T> {}

#[derive(Clone, Copy, Debug)]
pub struct DevWeight {
    pub ptr: u64,
    pub ty: u32,
    pub k: usize,
    pub n: usize,
    pub row_bytes: usize,
    /// Optional XMX-packed copy for Q8_0 dense weights (quants [N][K] followed
    /// by scales [N][K/32] fp16, same total bytes as `row_bytes * n`).
    pub xmx_ptr: u64,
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
    /// Per-descriptor type / row count (loader), used to split an ESIMD
    /// batch launch into contiguous same-type runs.
    tys: [u32; 8],
    ns: [u32; 8],
    /// All descriptors satisfy an ESIMD fast path (set by the loader).
    oks: bool,
}

impl BatchRef {
    fn new(desc_buf: u64, max_n: usize, ys: &[u64]) -> Self {
        let mut a = [0u64; 8];
        for (i, &y) in ys.iter().enumerate() {
            a[i] = y;
        }
        BatchRef { desc_buf, ndesc: ys.len() as u32, max_n, ys: a, tys: [0; 8], ns: [0; 8], oks: false }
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
    k_cache: u64,   // [max_ctx][nkv*hd] f32 (when kv_quant == 0)
    v_cache: u64,   // [max_ctx][nkv*hd] f32 (when kv_quant == 0)
    k_q: u64,       // int8 codes [max_ctx][nkv*hd] (kv_quant != 0)
    k_s: u64,       // fp16 scales [max_ctx][nkv][hd/64]
    v_q: u64,       // int8 codes or q4_0 blocks (kv_quant != 0)
    v_s: u64,       // fp16 scales [max_ctx][nkv][hd/64] (int8 V)
    raw_cache: u64, // [max_ctx][idim] raw indexer keys (bf16, 2 B/elem)
    pooled: u64,    // [max_bid][idim] pooled+normed+roped indexer keys (bf16)
    dead: u64,      // [idim] normed+roped key of token 0 (spare for tail cells)
    /// bf16 K/V copies for the long-context sparse attention kernel (lazily
    /// allocated by `ensure_qsa_kv16`, grown with the f32 cache).
    k16: u64,
    v16: u64,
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

/// Copy `entries` expert blobs from the mmap'd tensors into a flat `slot_bytes`-strided buffer.
fn copy_experts_parallel(
    info: &[ExpertInfo],
    entries: &[(usize, usize)],
    base_addr: usize,
    slot_bytes: usize,
) {
    use rayon::prelude::*;
    entries.par_iter().enumerate().for_each(|(i, &(l, e))| {
        let ex = &info[l];
        let srcs = [
            unsafe { row_slice(ex.gate_addr, e * ex.ff, ex.gate_rb, ex.ff) },
            unsafe { row_slice(ex.up_addr, e * ex.ff, ex.up_rb, ex.ff) },
            unsafe { row_slice(ex.down_addr, e * ex.hidden, ex.down_rb, ex.hidden) },
        ];
        let dst = base_addr + i * slot_bytes;
        unsafe {
            std::ptr::copy_nonoverlapping(srcs[0].as_ptr(), dst as *mut u8, srcs[0].len());
            std::ptr::copy_nonoverlapping(
                srcs[1].as_ptr(),
                (dst as *mut u8).add(ex.gate_bytes),
                srcs[1].len(),
            );
            std::ptr::copy_nonoverlapping(
                srcs[2].as_ptr(),
                (dst as *mut u8).add(ex.gate_bytes + ex.up_bytes),
                srcs[2].len(),
            );
        }
    });
}

/// Token id at global position `p` during a prefill chunk (history + chunk).
fn chunk_token_at(s: &Session, chunk: &[i32], pos0: usize, p: isize) -> i32 {
    if p < 0 {
        return -1;
    }
    let p = p as usize;
    if p >= pos0 {
        chunk[p - pos0]
    } else {
        s.tokens.get(p).copied().unwrap_or(-1)
    }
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
#[derive(Clone, Copy)]
struct Ws {
    r: u64,         // [hc, n]
    xn: u64,        // [hc, n]
    xq: u64,        // [hc, n]
    gate: u64,      // [hc, n]
    lo: u64,        // [lo_len]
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
    qsa_kf: u64,       // [nkv, hd] raw K projection scratch (quantized KV path)
    qsa_vf: u64,       // [nkv, hd] raw V projection scratch (quantized KV path)
    qsa_ikf: u64,      // [idim] raw indexer K projection scratch (bf16 convert source)
    qsa_scores: u64,   // [max_bid + 1] indexer block scores (+ dead key)
    qsa_logits: u64,   // [nh, max_ctx] attention score scratch
    qsa_ids: u64,      // [max_ctx] selected indexer cell ids (u32)
    bases: u64,        // [topk] device pointers of selected experts (u64)
    cpu_partial: u64,  // [n] weighted sum of CPU-computed (non-resident) experts
}

/// Floats per prefill token slot in the multi-token workspace arena.
#[derive(Clone, Copy)]
struct WsOff {
    r: usize,
    xn: usize,
    xq: usize,
    gate: usize,
    lo: usize,
    inject: usize,
    mixed: usize,
    block_out: usize,
    qkv: usize,
    z: usize,
    alpha: usize,
    beta_raw: usize,
    dec: usize,
    beta: usize,
    h: usize,
    gy: usize,
    router: usize,
    gu: usize,
    acts: usize,
    downs: usize,
    weights: usize,
    g_gate: usize,
    ple_emb: usize,
    ple_key: usize,
    ple_value: usize,
    ple_key_n: usize,
    ple_query_n: usize,
    ple_gated: usize,
    ple_normed: usize,
    qsa_qfull: usize,
    qsa_qn: usize,
    qsa_iq: usize,
    qsa_attn: usize,
    qsa_kf: usize,
    qsa_vf: usize,
    qsa_ikf: usize,
    bases: usize,
    cpu_partial: usize,
    total: usize,
}

/// Maximum number of prompt tokens processed together in a prefill chunk.
/// Larger chunks amortise the expert working set and the per-layer host round
/// trips over many more tokens (a 4096-token chunk reads every expert once
/// per layer instead of once per 1024-token piece); the workspace arena is
/// sized to `prefill_batch` slots at load time (HAOMANA_PREFILL_BATCH).
const PREFILL_MAX_BATCH: usize = 4096;
/// Fixed verify-window maximum for the MTP draft layer (heads/kernels handle 4).
pub(crate) const MTP_MAX_ROWS: usize = 4;
/// Row count of the small post-prefill buffer set kept for MTP/DFlash verify
/// windows. Verify uses at most `MTP_MAX_ROWS` rows; 16 leaves margin for the
/// grouped fallback. The 4096-row prefill arena (~553 MiB plus its companions)
/// is released after prefill so the freed VRAM grows the expert cache instead.
const VERIFY_BUF_ROWS: usize = 16;

/// ESIMD dense GEMV single-row kernel name for a GGML weight type.
fn esimd_single_kernel(ty: u32) -> Option<&'static str> {
    match ty {
        8 => Some("esimd_q8_k1"),
        13 => Some("esimd_q5k_k1"),
        14 => Some("esimd_q6k_k1"),
        30 => Some("esimd_bf16_k1"),
        _ => None,
    }
}

/// ESIMD multi-token GEMV kernel name for a GGML weight type.
fn esimd_mt_kernel(ty: u32) -> Option<&'static str> {
    match ty {
        8 => Some("esimd_mt_q8_k1"),
        13 => Some("esimd_mt_q5k_k1"),
        30 => Some("esimd_mt_bf16_k1"),
        _ => None,
    }
}

/// Fast-path alignment precondition of the ESIMD kernels (16-byte aligned
/// weight rows; the per-row runtime check in the kernel falls back otherwise,
/// which is slower than OpenCL).
fn esimd_aligned(ty: u32, k: usize) -> bool {
    match ty {
        8 | 13 => k % 256 == 0,
        14 => k % 2048 == 0,
        30 => k % 64 == 0,
        _ => false,
    }
}

/// Fast-path precondition of the ESIMD batch kernel for one descriptor.
fn esimd_batch_desc_ok(d: &BatchDesc) -> bool {
    d.n > 0
        && (d.x & 15) == 0
        && (d.y & 15) == 0
        && (d.w & 15) == 0
        && match d.ty {
            8 => d.k % 256 == 0 && d.row_bytes == d.k / 32 * 34,
            13 => d.k % 256 == 0 && d.row_bytes == d.k / 256 * 176,
            14 => d.k % 2048 == 0 && d.row_bytes == d.k / 256 * 210,
            30 => d.k % 64 == 0 && d.row_bytes == d.k * 2,
            _ => false,
        }
}

/// K-split count for the ESIMD batch kernel: small-N descriptors (hc down /
/// inject, router, alpha/beta) split K so the work-groups fill the GPU.
/// `total_n` is the sum of rows over the same-type run; aim for >= 8
/// work-groups per Xe core (160 on the B570, 20 cores) with rows_per_wg =
/// 32 / ks. Cap at ks = 8.
fn esimd_batch_ks(ty: u32, total_n: usize) -> u32 {
    // Split K only for small Q8_0 runs (hc down N=256 + inject N=4, alpha/beta
    // N=32): a 32-thread work-group covers 32 rows at ks=1, so these runs
    // would otherwise launch 1-9 work-groups. Larger runs (shared experts
    // 1024 rows, qkv/gate 12288 rows) are occupancy-bound and the SLM reduce
    // + barrier of a K-split cost more than they gain (measured: moe.batch1
    // 20.7 -> 26.4 us when the 256-row BF16 router run was split ks=8).
    // BF16 runs stay at ks=1 (the router logits feed a latency-critical sync).
    if total_n == 0 || (ty != 8 && ty != 30) || total_n > 1024 {
        return 1;
    }
    let mut ks = 1u32;
    while ks < 16 && total_n * (ks as usize) < 64 * 32 {
        ks *= 2;
    }
    ks
}

/// K-split count for the multi-token ESIMD GEMV kernels (`DenseGemvMt`,
/// `esimd_gemv_mt2/mt4`): aim for at least 64 work-groups
/// (`ceil(n*ks/32) * ceil(m/4)`) so small-N projections (hc down/inject,
/// router, shared gate/up, alpha/beta) fill the 20 Xe cores; cap at ks = 8.
fn mt_ks(n: usize, m: usize) -> u32 {
    let tok_groups = m.div_ceil(4).max(1);
    let mut ks = 1u32;
    while ks < 8 && (n * ks as usize).div_ceil(32) * tok_groups < 64 {
        ks *= 2;
    }
    ks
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

/// Maximum selected cells the batched sparse-attention kernel can hold
/// (`HM_QSA_MAXSEL` in haomana.cl).
const QSA_SPARSE_MAXSEL: usize = 2176;

/// Dedicated rayon pool for memory-bound prefill work (host expert copies,
/// chunk routing, sparse cell selection). The default rayon pool is sized for
/// the CPU-miss GEMV (a few threads per core); those copies and token loops
/// scale with the logical cores, so they run on this wider pool.
fn wide_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).max(8);
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("hm-wide-{i}"))
            .build()
            .expect("wide rayon pool")
    })
}

/// Cells attended by the token that sees `n_kv` keys once `n_kv` is past the
/// indexer top-k width, from the block scores `bs` (`bs[j]` = pooled block j,
/// `bs[n_bid]` = dead key). Same result as the per-token path's sort of every
/// cell by (score desc, index asc) truncated to `width`: the incomplete tail
/// block counts as one more block scored `bs[n_bid] + 1e9`, blocks are taken
/// in (score desc, index asc) order until `width` cells are filled, and the
/// cells are returned in ascending order.
fn qsa_select_cells(bs: &[f32], n_kv: usize, rblock: usize, width: usize, out: &mut Vec<u32>) {
    let n_bid = n_kv / rblock;
    let tail = n_kv - n_bid * rblock;
    let nblk = n_bid + usize::from(tail > 0);
    // Blocks taken in order fill `width` cells: width / rblock full blocks plus
    // at most one partial one, plus the tail block if it is not among them.
    let k_max = (width / rblock + 2).min(nblk);
    // Pack (descending score, ascending index) into one u64 key so the
    // selection and the sort compare plain integers: the ordered f32 bits
    // inverted so larger scores sort first, ties broken by the smaller index.
    // NaN scores map to the lowest priority (same as partial_cmp == None).
    let key = |j: usize| -> u64 {
        let s = if j < n_bid { bs[j] } else { bs[n_bid] + 1e9 };
        let b = s.to_bits();
        let ord = if (b & 0x7fff_ffff) > 0x7f80_0000 {
            0u32
        } else if (b & 0x8000_0000) != 0 {
            !b
        } else {
            b ^ 0x8000_0000
        };
        ((!ord) as u64) << 32 | (j as u32 as u64)
    };
    let mut keys: Vec<u64> = Vec::with_capacity(nblk);
    for j in 0..nblk {
        keys.push(key(j));
    }
    if k_max < nblk {
        keys.select_nth_unstable(k_max - 1);
        keys.truncate(k_max);
    }
    keys.sort_unstable();
    // Mark how many cells each selected block contributes (a partial last
    // block contributes only the remainder cells), then emit in ascending
    // block order: the ids come out sorted without a final sort.
    let mut take = vec![0u8; nblk];
    let mut rem = width.min(n_kv);
    for &k in &keys {
        if rem == 0 {
            break;
        }
        let j = (k & 0xffff_ffff) as usize;
        let cells = if j < n_bid { rblock } else { tail };
        let t = cells.min(rem);
        take[j] = t as u8;
        rem -= t;
    }
    out.clear();
    for j in 0..nblk {
        let t = take[j] as usize;
        if t > 0 {
            let base = (j * rblock) as u32;
            for i in 0..t {
                out.push(base + i as u32);
            }
        }
    }
}

/// Row-block size of the tiled stream MoE kernels for the given per-expert
/// row counts. A tile costs one weight decode plus BM / 16 DPAS units, and on
/// the B570 a decode is worth about 3.6 DPAS units (GU kernel, B570
/// measurement), so the padded cost of a block size is
/// `sum_e ceil(rows_e / BM) * (3.6 + BM / 16)`; the smallest block of the
/// cheapest size wins ties (least padding).
fn moe_tq_pick_bm(row_counts: impl Iterator<Item = usize>) -> usize {
    let counts: Vec<usize> = row_counts.filter(|&r| r > 0).collect();
    if counts.is_empty() {
        return 16;
    }
    // Larger BM amortises the per-K-step SLM staging / barrier overhead over
    // more DPAS work per thread, which outweighs the padding waste once an
    // expert averages enough rows. Measured prefill (f400 prefix chunks,
    // 6500 MiB): 512 tok (avg 16 rows) -> BM 16; 1024 (32) -> 32; 2048 (64)
    // and 4096 (128) -> BM 128 (2048: 2.84 -> 2.58 s, 4096: 4.70 -> 4.25 s).
    let avg = counts.iter().sum::<usize>() / counts.len();
    if avg >= 48 {
        128
    } else if avg >= 24 {
        32
    } else {
        16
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

/// Re-encode a dense weight (Q5_K / Q6_K ...) into the XMX DPAS Q8-compatible
/// packed layout: per-32 symmetric int8 blocks -> VNNI 16x16 quants tiles +
/// per-block fp16 scales.  Quantising 5-6 bit source blocks to 8 bit in the
/// same 32-element blocks adds error far below the source step, so the
/// existing `xmx_q8` kernel can run these weights without a dedicated ESIMD
/// kernel.
fn pack_xmx_q8_reencoded(
    be: &L0Backend,
    g: &Gguf,
    name: &str,
    nrows: usize,
    k: usize,
) -> Result<Option<u64>, String> {
    use rayon::prelude::*;
    if k % 32 != 0 || k % 16 != 0 {
        return Ok(None);
    }
    let w = Weight::new(g, name)?;
    let ntiles = nrows.div_ceil(16);
    let kblocks = k / 32;
    let mut quants = vec![0u8; ntiles * k * 16];
    let mut scales = vec![0u8; ntiles * k];
    let res: Result<(), String> = quants
        .par_chunks_mut(k * 16)
        .zip(scales.par_chunks_mut(k))
        .enumerate()
        .try_for_each(|(nt, (qpart, spart))| -> Result<(), String> {
            let mut vals = vec![0f32; k];
            let mut q = [0i8; 32];
            for c in 0..16 {
                let n = nt * 16 + c;
                if n >= nrows {
                    continue;
                }
                w.dequant_row(n, &mut vals)?;
                for b in 0..kblocks {
                    let base = b * 32;
                    let mut amax = 0f32;
                    for i in 0..32 {
                        let a = vals[base + i].abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
                    let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
                    let dh = dflash::f32_to_f16(d);
                    let so = b * 32 + c * 2;
                    spart[so] = dh as u8;
                    spart[so + 1] = (dh >> 8) as u8;
                    if d != 0.0 {
                        for i in 0..32 {
                            q[i] = (vals[base + i] * inv).round().clamp(-127.0, 127.0) as i8;
                        }
                    } else {
                        q.fill(0);
                    }
                    for h in 0..2 {
                        let kt = b * 2 + h;
                        let tile_off = kt * 256;
                        for kp in 0..8 {
                            let i0 = h * 16 + 2 * kp;
                            let o = tile_off + kp * 32 + c * 2;
                            qpart[o] = q[i0] as u8;
                            qpart[o + 1] = q[i0 + 1] as u8;
                        }
                    }
                }
            }
            Ok(())
        });
    res?;
    let total = quants.len() + scales.len();
    let ptr = be
        .alloc_device(total)
        .map_err(|e| format!("alloc {name} xmx packed: {e}"))?;
    be.copy_h2d(ptr, quants.as_ptr(), quants.len())
        .map_err(|e| format!("h2d {name} xmx quants: {e}"))?;
    be.copy_h2d(ptr + quants.len() as u64, scales.as_ptr(), scales.len())
        .map_err(|e| format!("h2d {name} xmx scales: {e}"))?;
    Ok(Some(ptr))
}

fn upload_weight(
    be: &L0Backend,
    g: &Gguf,
    name: &str,
    as_bf16: bool,
    xmx_q6k: bool,
) -> Result<DevWeight, String> {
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
        return Ok(DevWeight { ptr, ty: 30, k: ne0, n: nrows, row_bytes: ne0 * 2, xmx_ptr: 0 });
    }
    let row_bytes = dequant::row_byte_size(t.ggml_type, ne0)
        .ok_or_else(|| format!("{name}: unsupported type {}", t.ggml_type))?;
    let bytes = row_bytes * nrows;
    if data.len() < bytes {
        return Err(format!("{name}: short tensor data {} < {bytes}", data.len()));
    }
    // 64-byte pad on both sides: the SLM tiled kernels' aligned window loads
    // (Q8_0 / Q6_K 34/210-byte block strides) may read up to 64 bytes around
    // a block edge.
    let raw_ptr = be
        .alloc_device(bytes + 128)
        .map_err(|e| format!("alloc {name} ({bytes} B): {e}"))?;
    let ptr = raw_ptr + 64;
    be.copy_h2d(ptr, data.as_ptr(), bytes)
        .map_err(|e| format!("h2d {name}: {e}"))?;
    // Q8_0 dense weights: optionally upload an XMX-friendly copy laid out as
    // DPAS B VNNI tiles (quants) plus per-tile fp16 scales; see xmx_gemm.cpp.
    let mut xmx_ptr = 0u64;
    let xmx_on = matches!(
        std::env::var_os("HAOMANA_XMX"),
        Some(v) if v != "0"
    );
    // Only shapes large enough to feed the XMX tile grid (N >= 1024 and
    // K >= 1024): small-N projections (hc down N=256, k/v and shexp N=512)
    // starve the one-work-item-per-tile DPAS kernel and are faster on the
    // OpenCL multi-token GEMV.
    if xmx_on && t.ggml_type == 8 && nrows >= 1024 && ne0 >= 1024 && ne0 % 32 == 0 && ne0 % 16 == 0 {
        let k = ne0;
        let qbytes = k / 32 * 34;
        let ntiles = nrows.div_ceil(16);
        let npad = ntiles * 16;
        let qtotal = npad * k;
        let stotal = npad * (k / 32) * 2;
        let mut packed = vec![0u8; qtotal + stotal];
        let ksteps = k / 16;
        let kblocks = k / 32;
        for nt in 0..ntiles {
            for kt in 0..ksteps {
                let b = kt >> 1;
                let halfoff = (kt & 1) * 16;
                let tile_off = (nt * ksteps + kt) * 256;
                let dst = &mut packed[tile_off..tile_off + 256];
                for c in 0..16 {
                    let n = nt * 16 + c;
                    if n >= nrows {
                        continue;
                    }
                    let src = &data[n * qbytes + b * 34 + 2 + halfoff..n * qbytes + b * 34 + 2 + halfoff + 16];
                    for kp in 0..8 {
                        let o = kp * 32 + c * 2;
                        dst[o] = src[2 * kp];
                        dst[o + 1] = src[2 * kp + 1];
                    }
                }
            }
        }
        for n in 0..nrows {
            let nt = n / 16;
            let c = n % 16;
            for b in 0..kblocks {
                let soff = qtotal + (nt * kblocks + b) * 32 + c * 2;
                let src = n * qbytes + b * 34;
                packed[soff] = data[src];
                packed[soff + 1] = data[src + 1];
            }
        }
        if let Ok(p) = be.alloc_device(packed.len()) {
            if be.copy_h2d(p, packed.as_ptr(), packed.len()).is_ok() {
                xmx_ptr = p;
            }
        }
    }
    // Q5_K dense projections (N >= 1024) and optionally the Q6_K head: build a
    // re-encoded Q8-compatible XMX packed copy so the DPAS Q8 kernel can run
    // them (weight read shared across 8-row tiles instead of 4-row chunks).
    if (xmx_on || xmx_q6k) && xmx_ptr == 0 && ne0 % 32 == 0 && ne0 % 16 == 0 {
        // Q5_K dense now runs on the raw-block DPAS kernel (xmx_q5k) without
        // an extra re-encoded copy; only the Q6_K head still uses the packed Q8
        // layout.
        let want = match t.ggml_type {
            14 if xmx_q6k && nrows >= 1024 && ne0 % 256 == 0 => true,
            _ => false,
        };
        if want {
            match pack_xmx_q8_reencoded(be, g, name, nrows, ne0) {
                Ok(Some(p)) => xmx_ptr = p,
                Ok(None) => {}
                Err(e) => eprintln!("[gpu] XMX pack {name} failed: {e}"),
            }
        }
    }
    Ok(DevWeight { ptr, ty: t.ggml_type, k: ne0, n: nrows, row_bytes, xmx_ptr })
}

pub use mtp::SpecStepOut;
pub use dflash::resolve_dflash_dir;

/// Resolve the MTP draft directory for a CLI/examples: explicit `--mtp` flag
/// or `HAOMANA_MTP` / `HAOMANA_MTP_DIR`; `HAOMANA_MTP=0` disables.
pub fn resolve_mtp_dir(trunk: &std::path::Path, flag: bool) -> Option<std::path::PathBuf> {
    let truthy = |v: &str| !matches!(v.trim(), "0" | "false" | "off" | "");
    if let Ok(v) = std::env::var("HAOMANA_MTP") {
        if !truthy(&v) {
            return None;
        }
    }
    if let Ok(d) = std::env::var("HAOMANA_MTP_DIR") {
        let d = d.trim();
        if !d.is_empty() {
            return Some(std::path::PathBuf::from(d));
        }
    }
    if flag || std::env::var("HAOMANA_MTP").map(|v| truthy(&v)).unwrap_or(false) {
        return Some(mtp::default_mtp_dir(trunk));
    }
    None
}

static NEXT_STATE_TAG: AtomicU64 = AtomicU64::new(1);

/// (total, available) physical RAM in bytes, (0, 0) when the query fails.
#[cfg(windows)]
fn phys_mem_bytes() -> (u64, u64) {
    #[repr(C)]
    struct MemStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemStatusEx) -> i32;
    }
    unsafe {
        let mut m: MemStatusEx = std::mem::zeroed();
        m.dw_length = std::mem::size_of::<MemStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            (m.ull_total_phys, m.ull_avail_phys)
        } else {
            (0, 0)
        }
    }
}

#[cfg(not(windows))]
fn phys_mem_bytes() -> (u64, u64) {
    (0, 0)
}

/// Available physical RAM in bytes (0 when the query fails).
fn available_phys_bytes() -> u64 {
    phys_mem_bytes().1
}

/// Ask the OS to prefetch file-backed mmap pages in parallel (Windows
/// `PrefetchVirtualMemory`); the PLE n-gram lookup otherwise pays ~16 serial
/// random page faults per token (~5 ms).
#[cfg(windows)]
pub(super) fn prefetch_virtual_memory(ranges: &[(usize, usize)]) {
    #[repr(C)]
    struct MemoryRangeEntry {
        virtual_address: *mut std::ffi::c_void,
        number_of_bytes: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn PrefetchVirtualMemory(
            process: *mut std::ffi::c_void,
            number_of_ranges: usize,
            memory_ranges: *mut MemoryRangeEntry,
            flags: u32,
        ) -> i32;
    }
    let entries: Vec<MemoryRangeEntry> = ranges
        .iter()
        .filter(|&&(_, n)| n > 0)
        .map(|&(a, n)| MemoryRangeEntry {
            virtual_address: a as *mut std::ffi::c_void,
            number_of_bytes: n,
        })
        .collect();
    if entries.is_empty() {
        return;
    }
    unsafe {
        let h = GetCurrentProcess();
        for chunk in entries.chunks(64) {
            let mut c: Vec<MemoryRangeEntry> = chunk
                .iter()
                .map(|e| MemoryRangeEntry {
                    virtual_address: e.virtual_address,
                    number_of_bytes: e.number_of_bytes,
                })
                .collect();
            PrefetchVirtualMemory(h, c.len(), c.as_mut_ptr(), 0);
        }
    }
}

#[cfg(not(windows))]
pub(super) fn prefetch_virtual_memory(_ranges: &[(usize, usize)]) {}

/// GPU-backed Qwen4-Exp model.
/// Asynchronous staging-pump DMA worker: `stage_pump_commit` hands it the
/// copy-engine H2D jobs for newly admitted experts and returns immediately, so
/// the host can route / launch the layer's MoE kernels while the copy engine
/// drains (the synchronous loop blocked ~0.15 ms per expert on the copy queue,
/// ~2-3 ms per verify round). `wait` drains all submitted batches.
/// Job sent to the pump worker thread.
enum PumpMsg {
    /// Copy-engine H2D jobs only (pinned source -> VRAM destination).
    Dma(Vec<(u64, u64, usize)>),
    /// Stage experts into the pinned pump buffer (mmap -> pinned memcpy) and
    /// then DMA them to VRAM. Doing the memcpy on the worker keeps the
    /// per-verify-round ~100 MB copy off the main thread's critical path.
    Stage {
        base: u64,
        copies: Vec<(u64, usize, usize)>,
        jobs: Vec<(u64, u64, usize)>,
    },
}

struct PumpWorker {
    tx: Option<std::sync::mpsc::Sender<PumpMsg>>,
    shared: Arc<(std::sync::Mutex<PumpShared>, std::sync::Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct PumpShared {
    submitted: u64,
    completed: u64,
    err: Option<String>,
}

impl PumpWorker {
    fn new(be: *const L0Backend) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<PumpMsg>();
        let shared = Arc::new((
            std::sync::Mutex::new(PumpShared { submitted: 0, completed: 0, err: None }),
            std::sync::Condvar::new(),
        ));
        let sh = shared.clone();
        let addr = be as usize;
        let handle = std::thread::Builder::new()
            .name("pump-dma".into())
            .spawn(move || {
                let be = unsafe { &*(addr as *const L0Backend) };
                while let Ok(msg) = rx.recv() {
                    let mut err: Option<String> = None;
                    let jobs = match msg {
                        PumpMsg::Dma(jobs) => jobs,
                        PumpMsg::Stage { base, copies, jobs } => {
                            for (off, src, len) in copies {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        src as *const u8,
                                        (base as *mut u8).add(off as usize),
                                        len,
                                    );
                                }
                            }
                            jobs
                        }
                    };
                    for (dst, src, bytes) in jobs {
                        if err.is_none() {
                            if let Err(e) = be.copy_h2d_async_copyq(dst, src as *const u8, bytes) {
                                err = Some(e.to_string());
                            }
                        }
                    }
                    if err.is_none() {
                        if let Err(e) = be.copyq_sync() {
                            err = Some(e.to_string());
                        }
                    }
                    let (m, cv) = &*sh;
                    let mut g = m.lock().unwrap();
                    if let Some(e) = err {
                        if g.err.is_none() {
                            g.err = Some(e);
                        }
                    }
                    g.completed += 1;
                    cv.notify_all();
                }
            })
            .expect("spawn pump-dma worker");
        PumpWorker { tx: Some(tx), shared, handle: Some(handle) }
    }

    fn submit(&self, jobs: Vec<(u64, u64, usize)>) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        self.send(PumpMsg::Dma(jobs))
    }

    fn submit_stage(
        &self,
        base: u64,
        copies: Vec<(u64, usize, usize)>,
        jobs: Vec<(u64, u64, usize)>,
    ) -> Result<(), String> {
        self.send(PumpMsg::Stage { base, copies, jobs })
    }

    fn send(&self, msg: PumpMsg) -> Result<(), String> {
        if let Some(tx) = &self.tx {
            tx.send(msg).map_err(|e| format!("pump worker send: {e}"))?;
        }
        let (m, _) = &*self.shared;
        m.lock().unwrap().submitted += 1;
        Ok(())
    }

    fn wait(&self) -> Result<(), String> {
        self.wait_upto(0)
    }

    /// Wait until at most `keep` submitted batches are still outstanding.
    fn wait_upto(&self, keep: u64) -> Result<(), String> {
        let (m, cv) = &*self.shared;
        let mut g = m.lock().unwrap();
        while g.completed + keep < g.submitted {
            g = cv.wait(g).unwrap();
        }
        if let Some(e) = g.err.take() {
            return Err(format!("pump dma: {e}"));
        }
        Ok(())
    }

    fn shutdown(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct OpGuard {
    active: Arc<AtomicUsize>,
    activity: Arc<AtomicU64>,
}

impl Drop for OpGuard {
    fn drop(&mut self) {
        self.activity.store(GpuModel::now_ms(), AtomicOrdering::SeqCst);
        self.active.fetch_sub(1, AtomicOrdering::SeqCst);
    }
}

/// Flush host cache lines for a range read by the GPU over PCIe and fence so
/// the writes are visible before a device flag is published.
#[inline]
fn clflush_host(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let end = ptr as usize + len;
        let mut p = (ptr as usize) & !63usize;
        while p < end {
            std::arch::x86_64::_mm_clflush(p as *const u8);
            p += 64;
        }
        std::arch::x86_64::_mm_mfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptr, len);
    }
}

pub struct GpuModel {
    pub model: Model,
    be: Box<L0Backend>,
    layers: Vec<LayerW>,
    batches: Vec<LayerBatches>,
    batch_gr_out: BatchRef,
    batch_ple: Option<BatchRef>,
    /// PLE projection descriptors for each workspace slot. They embed absolute
    /// workspace pointers, so they are rebuilt whenever the buffer set is
    /// reallocated (full prefill set <-> small verify set).
    prefill_ple_desc: Cell<u64>,
    /// Multi-token descriptors for BF16 dense projections (router, indexer
    /// iq/ik) so batched prefill uses the same hm_gemv_batch kernel as decode.
    prefill_router_desc: Cell<u64>,
    prefill_qsa_desc: Cell<u64>,
    /// ESIMD batch fast-path eligibility of the prefill descriptor arrays.
    prefill_ple_ok: Cell<bool>,
    prefill_router_ok: Cell<bool>,
    prefill_qsa_ok: Cell<bool>,
    qsa_devs: RefCell<Vec<Option<QsaDev>>>,
    /// Currently allocated QSA KV/raw capacity (tokens); grows on demand up to
    /// `qsa_max_ctx`. Short sessions allocate only a fraction of the max context
    /// and the freed VRAM becomes expert cache slots.
    qsa_kv_ctx: Cell<usize>,
    /// Load-time baseline capacity; `shrink_qsa_kv_capacity` returns to it when
    /// a new session starts so grown KV does not permanently eat the pool.
    qsa_kv_base: usize,
    /// Configured draft count for a deferred (lazy) MTP load.
    mtp_drafts: usize,
    /// P0-8: QSA KV/raw/pooled caches live in pinned host memory (long-context rk4v4).
    host_kv: bool,
    /// Per-layer position up to which `k16`/`v16` are packed (`qsa_sparse_mt`).
    qsa_kv16_upto: RefCell<Vec<usize>>,
    rope_inv: u64, // [n_rot/2] f64 RoPE inverse frequencies
    rope_tab: u64, // [max_ctx][2*(n_rot/2)] f32 precomputed RoPE cos/sin
    expert_info: Vec<ExpertInfo>,
    /// Optional pinned host RAM complement of routed experts (flat
    /// `[gate|up|down]` blobs in `slot_bytes` slots) preloaded at model load,
    /// ordered by the embedded hot-expert profile. Pinned memory is never
    /// trimmed by the OS, so CPU misses and admission copies read warm RAM.
    /// Zero when disabled.
    host_pool: u64,
    /// Chunked pinned mirror: chunk pointers, slots per chunk (0 = single block at `host_pool`).
    host_pool_chunks: Vec<u64>,
    host_pool_chunk_slots: usize,
    host_pool_pinned_slots: usize,
    host_pool_anon: u64,
    host_pool_anon_buf: Vec<u8>,
    host_pool_slots: Vec<AtomicU32>,
    host_pool_thread: Option<std::thread::JoinHandle<()>>,
    host_pool_stop: Arc<AtomicBool>,
    head: DevWeight,
    out_hc_norm: u64,
    out_hc_down: DevWeight,
    out_hc_up: DevWeight,
    ple: Option<PleDev>,
    // activation / state workspace for the device pipeline
    ws: Ws,
    // per-token workspace arena for batched prefill (PREFILL_MAX_BATCH slots)
    wsb_base: Cell<u64>,
    ws_off: WsOff,
    /// Prefill chunk slot capacity (HAOMANA_PREFILL_BATCH at load time).
    prefill_batch: usize,
    /// Split-K partial slices scratch for the SLM Q8_0 tile (16 slices x
    /// prefill_batch x 256 f32).
    split_partial: Cell<u64>,
    /// BF16 weight scratch for the ported grouped-GEMM prefill path
    /// (dequant quantised rows -> bf16, run xmx_gg_bf16).
    gg_scratch: Cell<u64>,
    gg_scratch_bytes: u64,
    gg_off_dev: Cell<u64>,
    gg_off_pinned: Cell<u64>,
    gg_off_m: Cell<usize>,
    /// Compact per-token routing weights for the prefill MoE combine kernel
    /// ([m][topk] f32), uploaded in one copy per layer.
    moe_w_dev: Cell<u64>,
    /// Persistent pinned PLE embedding staging ([prefill_batch][n] f32) so the
    /// async H2D copy of a token's embedding no longer needs a host sync.
    pinned_ple_mt: Cell<u64>,
    /// One-token PLE staging slot used by single-token decode (kept allocated
    /// after the batched-prefill buffers are released).
    pinned_ple_dec: u64,
    /// P0/P1-5 fused MoE mega-kernel barrier counters (device, 256 B, zeroed
    /// at load) and its launch generation / grid configuration.
    moe_mega_bar: u64,
    /// Host-pinned flag raised by the host after writing the CPU-expert
    /// partial into pinned host memory; the mega-kernel polls it in phase 2
    /// and reads the partial directly from pinned host memory.
    moe_mega_hflag: u64,
    moe_mega_gen: Cell<u32>,
    moe_mega_grid: u32,
    moe_mega_spins: u32,
    moe_mega_on: bool,
    /// GR up-mix kernel rows per thread: 2 (default), 4, or 0 = old 1-row kernel.
    gr_upmix_r: u32,
    batch_mode: Cell<bool>,
    batch_route_slot: Cell<usize>,
    batch_routes: RefCell<Vec<Vec<u8>>>,
    pinned_router: u64,
    pinned_bases: u64,
    pinned_cpu_partial: u64,
    pinned_mixed: u64,
    pinned_r: u64,
    pinned_logits: u64,
    pinned_seq: u64,
    pinned_scores: u64,
    // Batched sparse QSA (chunks that reach past the indexer top-k width):
    // block scores [prefill_batch][qsa_score_row] and the selected cell ids of
    // every token [prefill_batch][qsa_width_cap], with pinned host mirrors.
    qsa_scores_mt: Cell<u64>,
    qsa_ids_mt: Cell<u64>,
    qsa_dec_part: u64,
    // Decode LUT (512 x u32) of the ESIMD rk4v4 sparse attention kernel.
    qsa_rk4_lut: Cell<u64>,
    pinned_scores_mt: Cell<u64>,
    pinned_ids_mt: Cell<u64>,
    qsa_score_row: usize,
    qsa_score_sb: usize,
    qsa_width_cap: usize,
    // per-window staging for merged cross-token MoE
    pinned_router_mt: Cell<u64>,
    /// Contiguous device router-logits buffer [prefill_batch][n_expert] f32:
    /// the router projection writes here with y_stride = n_expert so the
    /// whole chunk's logits move to the host in one D2H copy instead of m
    /// separate per-slot copies.
    router_mt_dev: Cell<u64>,
    pinned_mixed_mt: Cell<u64>,
    pinned_bases_mt: Cell<u64>,
    pinned_weights_mt: Cell<u64>,
    pinned_partial_mt: Cell<u64>,
    /// Verify multi-token MoE meta (416 B): bases[4*8] u64, hs[4] u32, use_cpu[4] u32, weights[4*8] f32.
    moe_mt_pin: u64,
    moe_mt_dev: u64,
    // batched-MoE expert-major job tables
    // [0..5): per-slot x_mixed, y_gate, y_up, x_acts, y_down (jobs*4 entries);
    // [5]: base per job; [6]: M per job
    moe_use_pinned: u64,
    moe_use_dev: [u64; 7],
    moe_meta_pinned: u64,
    moe_meta_dev: u64,
    /// Phase-B job base table (down) for the streaming large-chunk MoE path.
    moe_base_b_pinned: u64,
    moe_base_b_dev: u64,
    moe_up_pinned: u64,
    moe_up_dev: u64,
    /// Double-buffered band scratch (VRAM + pinned host) for streaming routed
    /// experts into the GPU-only large-chunk prefill MoE path.
    stream_vram: Cell<u64>,
    stream_pinned: Cell<u64>,
    stream_layer_bytes: usize,
    /// Background streaming-prefetch worker (layer, handle). Copies the layer's
    /// expert slices mmap -> pinned and issues the copy-engine DMA while the
    /// main thread keeps queueing the layer's dense kernels.
    stream_job: RefCell<Option<(usize, std::thread::JoinHandle<Result<(), String>>)>>,
    /// Cache-resident experts of the layer being streamed: per-expert cache
    /// slot (usize::MAX when not resident) and compacted stream-bank slot
    /// (u32::MAX when resident). Resident experts are read in place from the
    /// expert cache; the rest are packed contiguously in the stream bank.
    stream_res_slots: RefCell<Vec<usize>>,
    /// Incremented whenever pool slots are released; paired with stream_bank_gen
    /// so speculative stream selections made before a shrink are never reused.
    pool_shrink_gen: Cell<u64>,
    stream_bank_gen: Cell<u64>,
    stream_bank_slot: RefCell<Vec<u32>>,
    stream_copy_ids: RefCell<Vec<usize>>,
    stream_bank_count: Cell<usize>,
    /// Routed experts of the most recent streamed layer (next-layer prediction).
    prev_layer_routed: RefCell<Vec<usize>>,
    /// Speculative next-layer staging into the other parity bank's pinned
    /// buffer: the background host copy runs during the previous layer; the
    /// DMA is issued by the main thread when the layer's MoE starts.
    spec_job: RefCell<Option<(usize, std::thread::JoinHandle<Result<(), String>>)>>,
    spec_ids: RefCell<Vec<usize>>,
    spec_layer: Cell<usize>,
    spec_dma_layer: Cell<usize>,
    /// Spec ids frozen for the layer whose bank was prepared this iteration.
    bank_spec_ids: RefCell<Vec<usize>>,
    bank_spec_layer: Cell<usize>,
    // expert staging + cache
    pinned_exp: u64,
    _pinned_exp_bytes: usize,
    /// Scratch VRAM slots + pinned host mirror used to offload miss experts
    /// onto the GPU for the current layer (`HAOMANA_GPU_MISS_SLOTS`).
    gpu_miss_slots: usize,
    dev_tmp: u64,
    pinned_tmp: u64,
    pub dense_bytes: usize,
    slot_bytes: usize,
    cache_slots: Cell<usize>,
    dev_cache: u64,
    cache_map: RefCell<HashMap<u32, usize>>,
    cache_slot_key: RefCell<Vec<Option<u32>>>,
    cache_ref: RefCell<Vec<bool>>,
    cache_inflight: RefCell<Vec<bool>>,
    cache_hand: Cell<usize>,
    /// Global LRU expert cache (replaces heat-admission + clock eviction):
    /// `cache_free` holds the not-yet-used slots, and `cache_prev`/`cache_next`
    /// form an intrusive doubly linked list with `cache_head` (MRU) / `cache_tail` (LRU).
    cache_lru: bool,
    /// Per-layer partitioned LFU cache policy (default): each layer owns a
    /// fixed slot range and admits/evicts by usage frequency, so hot experts
    /// stabilise and stop churning (eliminates the per-token staging DMA).
    cache_lfu: bool,
    cache_margin: u32,
    cache_freq: RefCell<Vec<u32>>,
    /// Adaptive cross-layer exchange (basalt-style): every `swap_every` decode
    /// tokens, rank all experts by the decayed LFU score and move up to
    /// `swap_budget` hot non-residents into VRAM by evicting the lowest-score
    /// residents anywhere in the cache (0 = off).
    swap_every: u64,
    swap_budget: usize,
    swap_margin: u32,
    swap_min_freq: u32,
    /// Prompt-fill recency tracker (`prompt_fill_layer_cache`, `HAOMANA_PFILL_RECENCY=0` disables).
    pf_recency: RefCell<PfRecency>,
    cache_layer_start: Vec<usize>,
    cache_layer_quota: Vec<usize>,
    /// Shared overflow slot range `[cache_pool_start, cache_pool_end)` that any
    /// layer may allocate beyond its base quota (HAOMANA_CACHE_POOL percent).
    /// Pool slots live in separate 16-slot device chunks so KV growth can free
    /// tail chunks; `cache_pool_end` shrinks as chunks are released.
    cache_pool_start: usize,
    cache_pool_end: Cell<usize>,
    dev_pool_chunks: RefCell<Vec<u64>>,
    cache_free: RefCell<Vec<u32>>,
    cache_prev: RefCell<Vec<u32>>,
    cache_next: RefCell<Vec<u32>>,
    /// Device bytes freed by stream_free/prefill_bufs_free, consumed by
    /// `grow_cache_pool_from_reclaim` after prefill (expert cache grown into
    /// the freed prefill/stream VRAM so decode keeps more experts resident).
    reclaim_bytes: Cell<usize>,
    /// Device bytes allocated by the current prefill buffer set (moved into
    /// `reclaim_bytes` when they are released).
    prefill_dev_bytes: Cell<usize>,
    /// Row count the current buffer set was allocated for: `prefill_batch`
    /// for the full prefill set, `VERIFY_BUF_ROWS` for the small verify set.
    buf_rows: Cell<usize>,
    /// Device bytes of the three batch-descriptor arrays of the current set.
    desc_bytes: Cell<usize>,
    /// Bytes currently added to the cache pool by post-prefill growth; freed
    /// again at the start of the next prefill so the arena can be rebuilt.
    cache_grown_bytes: Cell<usize>,
    cache_head: Cell<u32>,
    cache_tail: Cell<u32>,
    cache_hits: Cell<u64>,
    cache_misses: Cell<u64>,
    state_tag: u64,
    quiet: Cell<bool>,
    qsa_max_ctx: usize,
    /// QSA KV cache storage: 0 = f32, 1 = int8 K/V, 2 = K8V4 (int8 K + rotated q4_0 V).
    kv_quant: u8,
    gemv_v1: bool,
    /// Plan B Phase 1: route dense decode GEMV (single-token and multi-token)
    /// through the SYCL/ESIMD AOT kernels; `HAOMANA_SYCL_DENSE=0` returns to OpenCL.
    sycl_dense: bool,
    /// Plan B Phase 1 sub-switches (require sycl_dense): batch GEMV (opt-in,
    /// `HAOMANA_SYCL_BATCH=1`) and the fused hyper-connection up-mix kernel
    /// (default on, `HAOMANA_SYCL_UPMIX=0` turns it off).
    sycl_batch: bool,
    sycl_upmix: bool,
    /// Plan B: SYCL/ESIMD routed-MoE decode kernels (IQ4_XS gate/up + act
    /// fused, Q4_K down); `HAOMANA_SYCL_MOE=0` falls back to OpenCL.
    sycl_moe: bool,
    perf: PerfCounters,
    // P2: CPU expert path + selective cache admission
    cpu_expert: bool,
    /// B1 pilot: missed experts held in the pinned host pool are computed on
    /// the GPU (routed MoE kernels read their weights over PCIe) while the
    /// CPU computes the remaining misses in parallel.
    bus_misses: bool,
    /// B1 diagnostics: misses offered to the bus path and how many moved.
    bus_moved: Cell<u64>,
    bus_offered: Cell<u64>,
    admit_threshold: u16,
    admit_max: usize,
    admit_left: Cell<usize>,
    heat: RefCell<Vec<Vec<u16>>>,
    token_count: Cell<u64>,
    pending_staging: RefCell<Vec<(u32, u32, u32)>>,
    /// Asynchronous staging pump: copies pending admitted experts from mmap into
    /// a ping-pong pinned buffer during the GPU dense window of the next layer,
    /// then issues the H2D copy right after the router sync.
    pump_enabled: bool,
    pump_pinned: u64,
    pump_entries: RefCell<Vec<(u32, u32)>>,
    pump_parity: Cell<usize>,
    pump_worker: Option<PumpWorker>,
    route_order: RefCell<Vec<usize>>,
    route_trace: RefCell<Option<std::fs::File>>,
    /// Per-layer, per-row routed experts of the last verify window, recorded in
    /// `moe_layer_mt` so the accepted draft rows can be committed to the LFU
    /// cache once the acceptance decision is known (`commit_verify_routes`).
    verify_routes: RefCell<Vec<u16>>,
    verify_m: Cell<usize>,
    verify_topk: Cell<usize>,
    verify_capture: Cell<bool>,
    /// Optional MTP draft layer + verify/rollback state (speculative decode).
    mtp: Option<mtp::MtpDev>,
    /// Optional DFlash2 block-parallel draft model (uses MTP verify buffers).
    dflash: Option<dflash::DflashDev>,
    /// Load-time VRAM budget in bytes (from `effective_budget()`), surfaced
    /// in the telemetry payload (`vram.budget_mb`).
    vram_budget: u64,
    /// Metadata for the telemetry payload: context size, MTP enabled.
    ctx_capacity: usize,
    mtp_enabled: bool,
    /// Background working-set trimmer (HAOMANA_TRIM_WS=1): sleeps until the
    /// model has been idle for HAOMANA_TRIM_IDLE_MS (default 3000 ms), then
    /// trims the process working set without stalling any request.
    trim_stop: Arc<AtomicBool>,
    trim_activity: Arc<AtomicU64>,
    trim_active: Arc<AtomicUsize>,
    trim_flag: Arc<AtomicBool>,
    trim_thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for GpuModel {
    fn drop(&mut self) {
        self.trim_stop.store(true, AtomicOrdering::SeqCst);
        if let Some(h) = self.trim_thread.take() {
            let _ = h.join();
        }
        if let Some(mut w) = self.pump_worker.take() {
            w.shutdown();
        }
        let _ = self.stream_prefetch_wait();
        self.host_pool_stop.store(true, AtomicOrdering::Relaxed);
        if let Some(h) = self.host_pool_thread.take() {
            let _ = h.join();
        }
        for p in self.host_pool_chunks.drain(..) {
            let _ = self.be.free(p);
        }
    }
}

impl GpuModel {
    pub fn load(trunk: impl AsRef<std::path::Path>, ple_path: Option<impl AsRef<std::path::Path>>) -> Result<Self, String> {
        let mtp_dir = mtp::resolve_mtp_dir_env(trunk.as_ref());
        let dflash_dir = dflash::resolve_dflash_dir(trunk.as_ref(), false);
        Self::load_inner(trunk, ple_path, QSA_MAX_CTX, mtp_dir, mtp::env_drafts(), dflash_dir, None)
    }

    /// Load with an explicit device KV/indexer cache capacity (`max_ctx`, clamped
    /// to [256, 65536]); `load` keeps the default 8192 used by the examples.
    pub fn load_with_ctx(
        trunk: impl AsRef<std::path::Path>,
        ple_path: Option<impl AsRef<std::path::Path>>,
        max_ctx_req: usize,
    ) -> Result<Self, String> {
        let mtp_dir = mtp::resolve_mtp_dir_env(trunk.as_ref());
        let dflash_dir = dflash::resolve_dflash_dir(trunk.as_ref(), false);
        Self::load_inner(trunk, ple_path, max_ctx_req, mtp_dir, mtp::env_drafts(), dflash_dir, None)
    }

    /// Load with `max_ctx_req` and no MTP/D flash draft layer; the worker can
    /// call `enable_mtp` later, on the first greedy request that needs it.
    /// Sampling requests (temperature > 0) never trigger it, so the ~1 GiB
    /// draft layer no longer costs ~600 expert-cache slots up front.
    pub fn load_with_ctx_deferred_mtp(
        trunk: impl AsRef<std::path::Path>,
        ple_path: Option<impl AsRef<std::path::Path>>,
        max_ctx_req: usize,
    ) -> Result<Self, String> {
        Self::load_inner(trunk, ple_path, max_ctx_req, None, mtp::env_drafts(), None, None)
    }

    /// Load with an explicit MTP draft layer directory (`None` = plain decode).
    pub fn load_with_mtp(
        trunk: impl AsRef<std::path::Path>,
        ple_path: Option<impl AsRef<std::path::Path>>,
        max_ctx_req: usize,
        mtp_dir: Option<&std::path::Path>,
        max_drafts: Option<usize>,
    ) -> Result<Self, String> {
        let dflash_dir = dflash::resolve_dflash_dir(trunk.as_ref(), false);
        Self::load_inner(
            trunk,
            ple_path,
            max_ctx_req,
            mtp_dir.map(|p| p.to_path_buf()),
            max_drafts.unwrap_or_else(mtp::env_drafts),
            dflash_dir,
            None,
        )
    }

    /// Load with explicit MTP and DFlash2 draft directories (either may be None).
    pub fn load_with_spec(
        trunk: impl AsRef<std::path::Path>,
        ple_path: Option<impl AsRef<std::path::Path>>,
        max_ctx_req: usize,
        mtp_dir: Option<&std::path::Path>,
        max_drafts: Option<usize>,
        dflash_dir: Option<&std::path::Path>,
    ) -> Result<Self, String> {
        Self::load_inner(
            trunk,
            ple_path,
            max_ctx_req,
            mtp_dir.map(|p| p.to_path_buf()),
            max_drafts.unwrap_or_else(mtp::env_drafts),
            dflash_dir.map(|p| p.to_path_buf()),
            None,
        )
    }

    /// Like `load_with_spec`, but sizes the prefill workspace arena for a
    /// prompt of `prompt_len` tokens: the slot count is rounded up to a power
    /// of two in [1024, 4096], so short prompts leave the spare VRAM to the
    /// expert cache while long prompts keep the full 4096-slot chunks.
    /// `HAOMANA_PREFILL_BATCH` still overrides the choice.
    pub fn load_with_spec_for_prompt(
        trunk: impl AsRef<std::path::Path>,
        ple_path: Option<impl AsRef<std::path::Path>>,
        max_ctx_req: usize,
        mtp_dir: Option<&std::path::Path>,
        max_drafts: Option<usize>,
        dflash_dir: Option<&std::path::Path>,
        prompt_len: usize,
    ) -> Result<Self, String> {
        Self::load_inner(
            trunk,
            ple_path,
            max_ctx_req,
            mtp_dir.map(|p| p.to_path_buf()),
            max_drafts.unwrap_or_else(mtp::env_drafts),
            dflash_dir.map(|p| p.to_path_buf()),
            Some(prompt_len),
        )
    }

    fn load_inner(
        trunk: impl AsRef<std::path::Path>,
        ple_path: Option<impl AsRef<std::path::Path>>,
        max_ctx_req: usize,
        mtp_dir: Option<std::path::PathBuf>,
        max_drafts: usize,
        dflash_dir: Option<std::path::PathBuf>,
        prefill_hint: Option<usize>,
    ) -> Result<Self, String> {
        crate::init_default_thread_pool();
        let t0 = Instant::now();
        // DFlash2 reuses the MTP verify buffers (snapshots + logits + argmax).
        let mut mtp_dir = mtp_dir;
        let mut max_drafts = max_drafts;
        if dflash_dir.is_some() && mtp_dir.is_none() {
            mtp_dir = Some(mtp::default_mtp_dir(trunk.as_ref()));
        }
        // MTP is opt-in: when the caller explicitly enables it, load the draft
        // layer even at large ctx (draft KV grows lazily and prompt KV fill is
        // batched). `HAOMANA_MTP_AUTOSKIP=1` restores the old auto-skip on long
        // prompts / long ctx; `HAOMANA_MTP_FORCE=1` still forces loading.
        let mtp_force = std::env::var("HAOMANA_MTP_FORCE")
            .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
            .unwrap_or(false);
        let mtp_autoskip = std::env::var("HAOMANA_MTP_AUTOSKIP")
            .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
            .unwrap_or(false);
        let long_prompt = prefill_hint.map_or(false, |n| n >= 4096);
        let long_ctx = max_ctx_req >= 16384;
        if mtp_dir.is_some() && dflash_dir.is_none() && !mtp_force && mtp_autoskip && (long_prompt || long_ctx) {
            eprintln!(
                "[gpu] long {} (ctx={}, prompt_hint={:?}): MTP draft weights not loaded (auto drafts=0; +~600 cache slots; HAOMANA_MTP_FORCE=1 overrides)",
                if long_prompt { "prompt" } else { "context" },
                max_ctx_req,
                prefill_hint
            );
            mtp_dir = None;
            max_drafts = 0;
        }
        // DFlash verify windows can hold up to MTP_MAX_ROWS-1 drafts; the MTP
        // snapshot buffer must cover the whole window.
        if dflash_dir.is_some() {
            max_drafts = max_drafts.max(MTP_MAX_ROWS - 1);
        }
        // Query the WDDM budget before our own allocations so CurrentUsage only
        // reflects other desktop applications. Dynamic: card capacity minus
        // other processes' resident bytes minus desktop/driver headroom, capped
        // by HAOMANA_VRAM_BUDGET_MB (a ceiling, not a hard target).
        let plan = crate::vram::effective_budget_plan();
        let (budget, budget_src) = (plan.bytes, plan.source);
        eprintln!(
            "[gpu] vram budget {} MiB ({}) [{}]",
            budget / 1048576,
            budget_src,
            plan.detail
        );
        let model = Model::load(trunk, ple_path)?;
        let cfg = model.cfg.clone();
        let g = &model.g;
        let be = Box::new(L0Backend::new().map_err(|e| format!("Level Zero init: {e}"))?);
        eprintln!(
            "[gpu] device: {:?} (init {:.2}s), memory heaps: {:?}",
            be.device_info().map(|i| i.name).unwrap_or_default(),
            t0.elapsed().as_secs_f32(),
            be.memory_properties().iter().map(|(n, b)| format!("{n}={:.2}GiB", *b as f64 / 1073741824.0)).collect::<Vec<_>>()
        );
        eprintln!(
            "[gpu] copy queue: {}",
            if be.has_copy_queue() { "dedicated COPY-only queue" } else { "none (fallback to compute queue)" }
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
        // Optional quantized QSA KV cache (STRATA-style): 0 f32, 1 int8 codes +
        // fp16 scale/64, 2 K8V4 (int8 K + FWHT-rotated q4_0 V), 3 rk4v4
        // (Hadamard-256 + G64 Lloyd-Max 4-bit K, G32 absmax INT4 V).
        // Default: auto — rk4v4 at >= 16K context, f32 below. f32 KV at 128K
        // is 5.2 GB and cannot live in the 6500 MiB budget: every doubling of
        // the lazy KV cache eats expert-cache slots (up to ~4.2 GiB at 128K,
        // leaving ~80 slots), so a long prompt would permanently slow every
        // later request. rk4v4 is 560 B/token/layer (0.72 GB at 128K). An
        // explicit HAOMANA_KV_QUANT always wins ("f32"/"none"/"0" = f32).
        let kv_env = std::env::var("HAOMANA_KV_QUANT").ok();
        let kv_auto = max_ctx >= 16384 && hd == 256 && nkv > 0;
        let kv_quant_req: u8 = match kv_env.as_deref() {
            Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                "int8" | "q8" => 1,
                "k8v4" | "hybrid" => 2,
                "rk4v4" | "rk44" | "rk4" => 3,
                "auto" | "" => {
                    if kv_auto {
                        3
                    } else {
                        0
                    }
                }
                _ => 0,
            },
            None => {
                if kv_auto {
                    3
                } else {
                    0
                }
            }
        };
        let kv_quant: u8 = if kv_quant_req == 0 {
            0
        } else if hd == 0
            || hd > 256
            || hd % 64 != 0
            || ((kv_quant_req == 2 || kv_quant_req == 3) && hd != 256)
        {
            eprintln!("[gpu] HAOMANA_KV_QUANT{} unsupported for head_dim={hd}; using f32 KV", kv_quant_req);
            0
        } else if nkv == 0 {
            0
        } else {
            kv_quant_req
        };
        if kv_quant != 0 {
            eprintln!(
                "[gpu] QSA KV cache quant: {} (nkv={nkv}, hd={hd}){}",
                match kv_quant {
                    1 => "int8",
                    2 => "k8v4",
                    _ => "rk4v4",
                },
                if kv_env.is_none() && kv_quant == 3 {
                    format!(" [auto: ctx {max_ctx} >= 16384; f32 KV would not fit the budget]")
                } else {
                    String::new()
                }
            );
        }
        // P0-8 pinned host KV tier: for long-context rk4v4 sessions keep the
        // QSA KV/raw/pooled caches in pinned host memory (device kernels access
        // it over PCIe; ~11.5 MB read per decode token fits the PCIe budget).
        // Opt-in only (`HAOMANA_HOST_KV=1`): it costs ~3 ms/token decode and
        // ~3x prefill time, so the default keeps rk4v4 KV in VRAM (0.72 GB at
        // 128K) and lets the pool shrink path give its bytes back on new
        // sessions.
        let host_kv = kv_quant == 3 && std::env::var("HAOMANA_HOST_KV").ok().as_deref() == Some("1");
        if host_kv {
            eprintln!(
                "[gpu] host KV tier: rk4v4 KV/raw/pooled in pinned host memory (ctx={max_ctx}, device kernels access host memory over PCIe)"
            );
        }
        // Lazy QSA KV/raw cache: allocate a smaller initial capacity and grow
        // on demand (see ensure_qsa_kv_capacity); HAOMANA_QKV_CTX overrides.
        // Host-tier caches are allocated at full context up front (no VRAM
        // growth / pool release).
        let kv_ctx = if host_kv {
            max_ctx
        } else {
            std::env::var("HAOMANA_QKV_CTX")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map(|v| v.clamp(32, max_ctx))
                .unwrap_or_else(|| max_ctx.min(2048))
        };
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
        // Precomputed RoPE cos/sin table for positions 0..max_ctx (built on the
        // GPU with the same double-precision formula as the inline path, so
        // norm+RoPE results are bit-identical; saves trig per normed row).
        let hrot = cfg.n_rot / 2;
        let rope_tab_bytes = (max_ctx * hrot * 2 * 4).max(4);
        let rope_tab = be
            .alloc_device(rope_tab_bytes)
            .map_err(|e| format!("alloc rope table: {e}"))?;
        let rt_grid = (max_ctx * hrot).div_ceil(256).max(1) as u32;
        be.launch_wg(
            "hm_qsa_rope_table",
            &[
                KernelArg::Ptr(rope_tab),
                KernelArg::Ptr(rope_inv),
                KernelArg::U32(cfg.n_rot as u32),
                KernelArg::U32(max_ctx as u32),
            ],
            [rt_grid, 1, 1],
            256,
        )
        .map_err(|e| format!("hm_qsa_rope_table: {e}"))?;
        be.synchronize().map_err(|e| format!("rope table sync: {e}"))?;

        for layer in 0..cfg.n_layer {
            let up = |suffix: &str| -> Result<DevWeight, String> {
                let name = format!("blk.{layer}.{suffix}");
                upload_weight(&be, g, &name, false, false)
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
                let alloc_kv = |bytes: usize, what: &str| -> Result<u64, String> {
                    if host_kv {
                        be.alloc_host_pinned(bytes)
                            .map_err(|e| format!("alloc host {what} L{layer}: {e}"))
                    } else {
                        be.alloc_device(bytes)
                            .map_err(|e| format!("alloc {what} L{layer}: {e}"))
                    }
                };
                let (k_cache, v_cache, k_q, k_s, v_q, v_s) = if kv_quant == 0 {
                    let kc = alloc_kv(kv_ctx * nkv * hd * 4, "qsa k cache")?;
                    let vc = alloc_kv(kv_ctx * nkv * hd * 4, "qsa v cache")?;
                    (kc, vc, 0u64, 0u64, 0u64, 0u64)
                } else if kv_quant == 3 {
                    // rk4v4: packed 4-bit codes (hd/2 bytes per head) + fp16
                    // scales (K: 4 per head, V: 8 per head).
                    let k_q = alloc_kv(kv_ctx * nkv * (hd / 2), "qsa k_q(rk4)")?;
                    let k_s = alloc_kv(kv_ctx * nkv * (hd / 64) * 2, "qsa k_s(rk4)")?;
                    let v_q = alloc_kv(kv_ctx * nkv * (hd / 2), "qsa v_q(rk4)")?;
                    let v_s = alloc_kv(kv_ctx * nkv * (hd / 32) * 2, "qsa v_s(rk4)")?;
                    (0u64, 0u64, k_q, k_s, v_q, v_s)
                } else {
                    let ngrp = hd / 64;
                    let code_bytes = kv_ctx * nkv * hd;
                    let scale_bytes = kv_ctx * nkv * ngrp * 2;
                    let k_q = alloc_kv(code_bytes, "qsa k_q")?;
                    let k_s = alloc_kv(scale_bytes, "qsa k_s")?;
                    let (v_q, v_s) = if kv_quant == 1 {
                        (
                            alloc_kv(code_bytes, "qsa v_q")?,
                            alloc_kv(scale_bytes, "qsa v_s")?,
                        )
                    } else {
                        let vq_bytes = kv_ctx * nkv * (hd / 32) * 18;
                        (
                            alloc_kv(vq_bytes, "qsa v_q4")?,
                            alloc_kv(scale_bytes, "qsa v_s(dummy)")?,
                        )
                    };
                    (0u64, 0u64, k_q, k_s, v_q, v_s)
                };
                let raw_cache = alloc_kv(kv_ctx * idim * 2, "qsa raw cache")?;
                let rblk = cfg.idx_block.max(1);
                let pooled_blocks = kv_ctx / rblk + 2;
                let pooled = alloc_kv(pooled_blocks * idim * 2, "qsa pooled")?;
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
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        raw_cache,
                        pooled,
                        dead,
                        k16: 0,
                        v16: 0,
                    }),
                )
            };
            qsa_devs.push(qdev);

            let router = upload_weight(&be, g, &format!("blk.{layer}.ffn_gate_inp.weight"), true, false)?;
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

        // The Q6_K head's XMX packed copy is reused by plain decode, prefill,
        // DFlash draft and verify head rows; it costs ~123 MiB extra VRAM
        // (+125 MiB packed Q8 vs 417 MiB raw) and runs ~2x faster than the raw
        // Q6_K GEMV. Enabled by default; HAOMANA_XMX_HEAD=0 disables it.
        let xmx_on = std::env::var_os("HAOMANA_XMX").map_or(false, |v| v != "0");
        let xmx_head = xmx_on
            || std::env::var_os("HAOMANA_XMX_HEAD").map_or(true, |v| {
                !matches!(v.to_string_lossy().trim(), "0" | "false" | "off" | "")
            });
        let mut head = upload_weight(&be, g, "output.weight", false, xmx_head)?;
        if head.xmx_ptr != 0 {
            // All head consumers use the packed copy; release the raw Q6_K
            // copy so only the +123 MiB packed overhead stays resident.
            if be.free(head.ptr).is_ok() {
                head.ptr = 0;
            }
        }
        let out_hc_norm = upload_f32_vec(&be, &host_vec(g, "output_hc_norm.weight")?)?;
        let out_hc_down = upload_weight(&be, g, "output_hc_down.weight", false, false)?;
        let out_hc_up = upload_weight(&be, g, "output_hc_up.weight", false, false)?;

        let ple = if let Some(pl) = cfg.ple_layer {
            let key = upload_weight(&be, g, &format!("blk.{pl}.ple_key.weight"), false, false)?;
            let value = upload_weight(&be, g, &format!("blk.{pl}.ple_value.weight"), false, false)?;
            let norm_key = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_norm_key.weight"))?)?;
            let norm_query = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_norm_query.weight"))?)?;
            let norm_conv = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_norm_conv.weight"))?)?;
            let conv_w = upload_f32_vec(&be, &host_vec(g, &format!("blk.{pl}.ple_conv1d.weight"))?)?;
            Some(PleDev { key, value, norm_key, norm_query, norm_conv, conv_w })
        } else {
            None
        };

        // Sum up everything uploaded (for the VRAM report), including the
        // optional XMX-packed copy so the expert cache budget reserves for it.
        let mut acc = |w: &DevWeight| {
            if w.ptr != 0 {
                dense_bytes += w.row_bytes * w.n;
            }
            if w.xmx_ptr != 0 {
                let npad = w.n.div_ceil(16) * 16;
                dense_bytes += npad * w.k + npad * (w.k / 32) * 2;
            }
        };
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
        // B1 pilot (opt-in): let the GPU compute missed experts that live in
        // the pinned host pool (reads their weights over PCIe) instead of the
        // CPU, with the CPU computing the remaining misses concurrently.
        let bus_misses = env_flag("HAOMANA_BUS_MISSES", false);
        let admit_threshold = std::env::var("HAOMANA_CACHE_ADMIT")
            .ok()
            .and_then(|v| v.trim().parse::<u16>().ok())
            .unwrap_or(1);
        // 128/token lets the 3072-slot cache warm on the first few tokens instead
        // of ~192 tokens: measured 45-token greedy 0.66 -> 0.80 hit rate,
        // cpu expert time 16 -> 8 ms/tok (stage 2 -> 6 ms/tok).
        let admit_max = std::env::var("HAOMANA_CACHE_ADMIT_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(128)
            .max(1);
        let slot_bytes = expert_info[0].gate_bytes + expert_info[0].up_bytes + expert_info[0].down_bytes;
        let pinned_slots = topk.max(admit_max);
        let pinned_exp_bytes = pinned_slots * slot_bytes;
        let pinned_exp = be.alloc_host_pinned(pinned_exp_bytes).map_err(|e| format!("alloc pinned experts: {e}"))?;
        // Cache policy knobs:
        //   HAOMANA_CACHE_LRU=1    global LRU replacement (admit every miss)
        //   HAOMANA_STAGE_PUMP=0   disable the staging pump (default ON: it moves
        //                          the admitted experts' mmap->pinned copy into the
        //                          next layer's dense GPU window, measured ~4 ms/tok
        //                          faster decode: 35 -> 31 ms/tok at 7.8K context)
        let cache_lru = env_flag("HAOMANA_CACHE_LRU", false);
        let pump_enabled = env_flag("HAOMANA_STAGE_PUMP", true);
        let pump_pinned = if pump_enabled {
            be.alloc_host_pinned(2 * PUMP_MAX * slot_bytes)
                .map_err(|e| format!("alloc pump pinned: {e}"))?
        } else {
            0
        };
        let pump_worker = if pump_enabled && pump_pinned != 0 {
            Some(PumpWorker::new(be.as_ref() as *const L0Backend))
        } else {
            None
        };
        // Host RAM complement of routed experts: `HAOMANA_HOST_POOL_MB` loads
        // the hottest experts into pinned memory (direct DMA to the VRAM
        // cache); `HAOMANA_HOST_POOL_ALL=1` (default) then copies every
        // remaining expert into an anonymous RAM buffer so CPU misses read warm
        // RAM instead of taking mmap page faults. `HAOMANA_HOST_POOL_MB=0`
        // disables both.
        // Default 0: prefaulted mmap page cache measured faster and loads much
        // faster than a dedicated pinned pool (36 ms vs 37-50 ms/token); pinned
        // remains available via HAOMANA_HOST_POOL_MB=8192.
        // Background preload: the pinned hot pool is filled by a worker thread
        // after load, so startup is not blocked (set 0 to disable).
        // 2026-12-17 GPU recheck: default 4096 slowed early decode (first 10
        // tokens 100.9 vs 51.9 ms, steady ~25.8 vs 24.9 ms at 160 tokens) with
        // identical hit rate because the 4 GiB copy competed with staging;
        // keep opt-in only.
        let host_pool_mb = std::env::var("HAOMANA_HOST_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let mut host_pool: u64 = 0;
        let mut host_pool_chunks: Vec<u64> = Vec::new();
        let mut host_pool_chunk_slots: usize = 0;
        let mut host_pool_pinned_slots = 0usize;
        let mut host_pool_anon: u64 = 0;
        let mut host_pool_anon_buf: Vec<u8> = Vec::new();
        let host_pool_slots: Vec<AtomicU32> = (0..cfg.n_layer * cfg.n_expert)
            .map(|_| AtomicU32::new(u32::MAX))
            .collect();
        let host_pool_stop = Arc::new(AtomicBool::new(false));
        let mut host_pool_thread: Option<std::thread::JoinHandle<()>> = None;
        if host_pool_mb > 0 {
            let hot: &[u8] = include_bytes!("../data/hot_experts_40x256.bin");
            let total = cfg.n_layer * cfg.n_expert;
            let hot_ok = hot.len() >= 8 && &hot[0..4] == b"HMHP";
            let hot_count = if hot_ok { ((hot.len() - 8) / 2).min(total) } else { 0 };
            let cap = ((host_pool_mb * 1024 * 1024) / slot_bytes).min(total);
            let pool_skip: usize = std::env::var("HAOMANA_HOST_POOL_SKIP")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            let entries: Vec<(usize, usize)> = (pool_skip..(pool_skip + cap).min(hot_count))
                .map(|i| {
                    let code = u16::from_le_bytes([hot[8 + 2 * i], hot[9 + 2 * i]]) as usize;
                    (code >> 8, code & 0xff)
                })
                .filter(|&(l, e)| l < cfg.n_layer && e < cfg.n_expert)
                .collect();
            let pinned_count = entries.len();
            let mut rest: Vec<(usize, usize)> = Vec::new();
            // Off by default: on a 32 GiB machine the full 16.25 GiB anonymous
            // mirror forces page-cache/working-set pressure and was measured
            // slower (cpu 18 ms vs 10 ms, load 20 s). Opt-in for larger RAM.
            if env_flag("HAOMANA_HOST_POOL_ALL", false) && hot_ok {
                let mut seen = vec![false; total];
                for &(l, e) in entries.iter() {
                    seen[l * cfg.n_expert + e] = true;
                }
                for i in 0..hot_count {
                    let code = u16::from_le_bytes([hot[8 + 2 * i], hot[9 + 2 * i]]) as usize;
                    let (l, e) = (code >> 8, code & 0xff);
                    if l < cfg.n_layer && e < cfg.n_expert && !seen[l * cfg.n_expert + e] {
                        seen[l * cfg.n_expert + e] = true;
                        rest.push((l, e));
                    }
                }
            }
            // 1. Anonymous RAM mirror of every expert outside the pinned pool
            //    (allocated before the pinned preload so the RAM check sees the
            //    real free memory, not the page cache of the pinned copy pass).
            if !rest.is_empty() {
                let need = rest.len() * slot_bytes;
                let reserve_mb = std::env::var("HAOMANA_HOST_POOL_RESERVE_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(4096);
                let free = available_phys_bytes();
                let need_with_reserve = (need as u64).saturating_add((reserve_mb as u64) * 1024 * 1024);
                if free > need_with_reserve {
                    let t = Instant::now();
                    let mut buf: Vec<u8> = Vec::new();
                    if buf.try_reserve_exact(need).is_ok() {
                        buf.resize(need, 0u8);
                        let base_addr = buf.as_mut_ptr() as usize;
                        copy_experts_parallel(&expert_info, &rest, base_addr, slot_bytes);
                        host_pool_anon = base_addr as u64;
                        for (i, &(l, e)) in rest.iter().enumerate() {
                            host_pool_slots[l * cfg.n_expert + e]
                                .store((pinned_count + i) as u32, AtomicOrdering::Relaxed);
                        }
                        eprintln!(
                            "[gpu] host expert mirror: +{} slots ({:.2} GiB) RAM in {:.2}s ({} of {} experts resident)",
                            rest.len(),
                            need as f64 / 1073741824.0,
                            t.elapsed().as_secs_f32(),
                            pinned_count + rest.len(),
                            total
                        );
                        host_pool_anon_buf = buf;
                    } else {
                        eprintln!(
                            "[gpu] host expert mirror: allocation of {:.2} GiB failed; using mmap",
                            need as f64 / 1073741824.0
                        );
                    }
                } else {
                    eprintln!(
                        "[gpu] host expert mirror: skip {} slots ({:.2} GiB), free RAM {:.2} GiB, reserve {} MiB",
                        rest.len(),
                        need as f64 / 1073741824.0,
                        free as f64 / 1073741824.0,
                        reserve_mb
                    );
                }
            }
            // 2. Pinned hot experts (direct DMA source for admission staging).
            //    The copy runs on a background thread; slots become visible to
            //    host_pool_slot() as soon as their blob has landed. Allocations
            //    are chunked (64 slots = ~104 MiB each) so the full 16.25 GiB
            //    mirror can be pinned on a 32 GiB machine without one huge
            //    contiguous locked block.
            if pinned_count > 0 && hot_ok && hot.len() >= 8 + pinned_count * 2 {
                let chunk_slots: usize = std::env::var("HAOMANA_HOST_POOL_CHUNK")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0)
                    .unwrap_or(64);
                let mut chunks: Vec<u64> = Vec::new();
                let mut alloc_err: Option<String> = None;
                let mut have = 0usize;
                while have < pinned_count {
                    let ns = chunk_slots.min(pinned_count - have);
                    match be.alloc_host_pinned(ns * slot_bytes) {
                        Ok(p) => {
                            chunks.push(p);
                            have += ns;
                        }
                        Err(e) => {
                            alloc_err = Some(e.to_string());
                            break;
                        }
                    }
                }
                if alloc_err.is_none() && have == pinned_count {
                    host_pool = chunks[0];
                    host_pool_chunks = chunks.clone();
                    host_pool_chunk_slots = chunk_slots;
                    host_pool_pinned_slots = pinned_count;
                    // Reserve the slots first (PENDING): prefault skips them
                    // and readers fall back to mmap until the copy lands.
                    const PENDING: u32 = u32::MAX - 1;
                    for &(l, e) in entries.iter() {
                        host_pool_slots[l * cfg.n_expert + e]
                            .store(PENDING, AtomicOrdering::Release);
                    }
                    let sb = slot_bytes;
                    let ne = cfg.n_expert;
                    let cs = chunk_slots;
                    let info_ptr = expert_info.as_ptr() as usize;
                    let info_len = expert_info.len();
                    let slots_ptr = host_pool_slots.as_ptr() as usize;
                    let slots_len = host_pool_slots.len();
                    let stop = host_pool_stop.clone();
                    let ent = entries.clone();
                    let chunks_t = chunks.clone();
                    let handle = std::thread::Builder::new()
                        .name("host-pool-preload".into())
                        .spawn(move || {
                            use rayon::prelude::*;
                            let t = Instant::now();
                            let done = std::sync::atomic::AtomicUsize::new(0);
                            const BATCH: usize = 256;
                            let mut base_i = 0usize;
                            while base_i < ent.len() {
                                if stop.load(AtomicOrdering::Relaxed) {
                                    break;
                                }
                                let end_i = (base_i + BATCH).min(ent.len());
                                ent[base_i..end_i].par_iter().enumerate().for_each(|(k, &(l, e))| {
                                    let i = base_i + k;
                                    let ci = i / cs;
                                    let dst = chunks_t[ci] as usize + (i % cs) * sb;
                                    unsafe {
                                        let infos = std::slice::from_raw_parts(
                                            info_ptr as *const ExpertInfo,
                                            info_len,
                                        );
                                        let info = &infos[l];
                                        let gs = row_slice(info.gate_addr, e * info.ff, info.gate_rb, info.ff);
                                        let us = row_slice(info.up_addr, e * info.ff, info.up_rb, info.ff);
                                        let ds = row_slice(
                                            info.down_addr,
                                            e * info.hidden,
                                            info.down_rb,
                                            info.hidden,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            gs.as_ptr(),
                                            dst as *mut u8,
                                            gs.len(),
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            us.as_ptr(),
                                            (dst + info.gate_bytes) as *mut u8,
                                            us.len(),
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            ds.as_ptr(),
                                            (dst + info.gate_bytes + info.up_bytes) as *mut u8,
                                            ds.len(),
                                        );
                                        let slots = std::slice::from_raw_parts(
                                            slots_ptr as *const AtomicU32,
                                            slots_len,
                                        );
                                        slots[l * ne + e].store(i as u32, AtomicOrdering::Release);
                                    }
                                });
                                done.fetch_add(end_i - base_i, AtomicOrdering::Relaxed);
                                base_i = end_i;
                            }
                            let done = done.load(AtomicOrdering::Relaxed);
                            eprintln!(
                                "[gpu] host expert pool: {done}/{} slots ({:.2} GiB) pinned preloaded in {:.2}s{}",
                                ent.len(),
                                (ent.len() * sb) as f64 / 1073741824.0,
                                t.elapsed().as_secs_f32(),
                                if done < ent.len() { " (stopped early)" } else { "" }
                            );
                        });
                    match handle {
                        Ok(h) => {
                            host_pool_thread = Some(h);
                            eprintln!(
                                "[gpu] host expert pool: {} slots ({:.2} GiB) pinned in {} chunks, background preload started",
                                pinned_count,
                                (pinned_count * slot_bytes) as f64 / 1073741824.0,
                                chunks.len()
                            );
                        }
                        Err(e) => {
                            eprintln!("[gpu] host expert pool thread spawn failed ({e}); copying synchronously");
                            for (i, &(l, e)) in entries.iter().enumerate() {
                                let ci = i / cs;
                                let dst = chunks[ci] as usize + (i % cs) * sb;
                                let info = &expert_info[l];
                                unsafe {
                                    let gs = row_slice(info.gate_addr, e * info.ff, info.gate_rb, info.ff);
                                    let us = row_slice(info.up_addr, e * info.ff, info.up_rb, info.ff);
                                    let ds = row_slice(info.down_addr, e * info.hidden, info.down_rb, info.hidden);
                                    std::ptr::copy_nonoverlapping(gs.as_ptr(), dst as *mut u8, gs.len());
                                    std::ptr::copy_nonoverlapping(us.as_ptr(), (dst + info.gate_bytes) as *mut u8, us.len());
                                    std::ptr::copy_nonoverlapping(ds.as_ptr(), (dst + info.gate_bytes + info.up_bytes) as *mut u8, ds.len());
                                }
                                host_pool_slots[l * ne + e].store(i as u32, AtomicOrdering::Release);
                            }
                        }
                    }
                } else {
                    for p in chunks {
                        let _ = be.free(p);
                    }
                    eprintln!(
                        "[gpu] host expert pool alloc failed ({}); discarding RAM mirror and using mmap",
                        alloc_err.unwrap_or_else(|| "short allocation".into())
                    );
                    host_pool = 0;
                    host_pool_chunks = Vec::new();
                    host_pool_chunk_slots = 0;
                    host_pool_pinned_slots = 0;
                    host_pool_anon = 0;
                    host_pool_anon_buf = Vec::new();
                    for s in host_pool_slots.iter() {
                        s.store(u32::MAX, AtomicOrdering::Relaxed);
                    }
                }
            }
        }

        if bus_misses {
            eprintln!(
                "[gpu] bus misses: ON (GPU computes misses held in the pinned host pool, {} pinned slots; rest on CPU)",
                host_pool_pinned_slots
            );
        }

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
            qsa_kf: f32buf(nkv * hd, "qsa_kf")?,
            qsa_vf: f32buf(nkv * hd, "qsa_vf")?,
            qsa_ikf: f32buf(idim, "qsa_ikf")?,
            qsa_scores: f32buf(max_bid + 2, "qsa_scores")?,
            qsa_logits: f32buf(nh * max_ctx, "qsa_logits")?,
            qsa_ids: f32buf(max_ctx, "qsa_ids")?,
            bases: be.alloc_device(topk * 8).map_err(|e| format!("alloc ws bases: {e}"))?,
            cpu_partial: f32buf(n, "cpu_partial")?,
        };
        // Split-cell decode attention partials: [nh, QSA_DEC_MAXSPLIT, hd+4] f32.
        let qsa_dec_part = be
            .alloc_device(nh * QSA_DEC_MAXSPLIT * (hd + 4) * 4)
            .map_err(|e| format!("alloc qsa_dec_part: {e}"))?;
        // Decode LUT of the ESIMD rk4v4 sparse attention kernel
        // (xmx_qsa_sparse_rk4): 256 K entries (the two nibbles of a packed
        // byte as signed levels), then 256 V entries ((nib - 7)); two fp16
        // per entry.
        let qsa_rk4_lut = if kv_quant == 3 && cfg.idx_top_k > 0 {
            let mut bytes = Vec::with_capacity(2048);
            for v in 0..512u32 {
                let byte = v & 0xff;
                let (lo, hi) = (byte & 15, byte >> 4);
                let w = if v < 256 {
                    let k = |c: u32| {
                        let lv = crate::rk4v4::RK4V4_LEVELS[(c & 7) as usize];
                        dflash::f32_to_f16(if c & 8 != 0 { -lv } else { lv }) as u32
                    };
                    k(lo) | (k(hi) << 16)
                } else {
                    (dflash::f32_to_f16(lo as f32 - 7.0) as u32)
                        | ((dflash::f32_to_f16(hi as f32 - 7.0) as u32) << 16)
                };
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            let p = be
                .alloc_device(bytes.len())
                .map_err(|e| format!("alloc qsa_rk4_lut: {e}"))?;
            be.copy_h2d(p, bytes.as_ptr(), bytes.len())
                .map_err(|e| format!("upload qsa_rk4_lut: {e}"))?;
            Cell::new(p)
        } else {
            Cell::new(0)
        };
        // Per-token workspace layout for batched prefill (one arena of
        // prefill_batch contiguous token slots). Only `r` (the residual), the
        // `mixed`/`block_out` handoff pair and four tiny per-layer handoff
        // buffers are live across a whole layer; every other field is scratch
        // for a single phase of the layer (hyper-connection read, PLE update,
        // GDN recurrence, QSA attention or MoE) and aliases one shared pool.
        // This cuts a token slot from 653 KiB to ~138 KiB with identical
        // arithmetic, so chunk 4096 fits in ~550 MiB of VRAM.
        let ws_off = {
            let a16 = |x: usize| (x + 15) & !15usize;
            let l_r = a16(hc_dim);
            let l_n = a16(n);
            let mut c = 0usize;
            let mut take = |len: usize| -> usize {
                let off = c;
                c += a16(len.max(1));
                off
            };
            let r = take(hc_dim);
            let mixed = take(n);
            // block_out is the previous phase's output: it is read by the next
            // norm kernel before the up-mix overwrites `mixed`, and MoE combine
            // overwrites it again after reading `mixed` (act kernel) earlier.
            let block_out = mixed;
            let inject = take(cfg.hc);
            let weights = take(topk);
            let g_gate = take(1);
            let bases = take(topk * 2);
            let cpu_partial = take(n);
            let pool = c;
            // gr_read: xn | xq / gate | lo. `gate` (up-projection output) reuses
            // xq's region: the down/inject GEMVs finish (barrier) before the up
            // GEMV writes it.
            let xn = pool;
            let xq = pool + l_r;
            let gate = xq;
            let lo = xq + l_r;
            let gr_end = lo + a16(lo_len);
            // PLE: key -> key_n (in-place norm), query_n + gated (in-place gate
            // after its dot reduction), emb, value, normed = key_n region.
            let ple_key = pool;
            let ple_key_n = ple_key;
            let ple_query_n = pool + l_r;
            let ple_gated = ple_query_n;
            let ple_emb = pool + 2 * l_r;
            let ple_value = ple_emb + l_n;
            let ple_normed = ple_key;
            let ple_end = ple_value + l_n;
            // GDN: qkv -> h (in-place conv, elementwise per channel) | z | gy |
            // dec / beta / alpha / beta_raw (the latter two are per-head tiny).
            let qkv = pool;
            let h = qkv;
            let z = qkv + a16(conv_c);
            let gy = z + a16(v_dim);
            let dec = gy + a16(v_dim);
            let beta = dec + a16(hv);
            let alpha = beta + a16(hv);
            let beta_raw = alpha + a16(hv);
            let gdn_end = beta_raw + a16(hv);
            // QSA: qfull | qn | attn | iq | kf | vf (the last two only when
            // KV is kept quantised).
            let qsa_qfull = pool;
            let qsa_qn = qsa_qfull + a16(nh * 2 * hd);
            let qsa_attn = qsa_qn + a16(nh * hd);
            let qsa_iq = qsa_attn + a16(nh * hd);
            let qsa_kf = qsa_iq + a16(ikh * idim);
            let qsa_vf = qsa_kf + a16(nkv * hd);
            let qsa_ikf = qsa_vf + a16(nkv * hd);
            let qsa_end = qsa_ikf + a16(idim);
            // MoE: gu and downs overlap (gu is dead once act finished; down
            // writes downs afterwards), acts sits after the larger of them so
            // it is disjoint from gu during act and from downs during down.
            // The router logits reuse the acts region: they are copied D2H
            // before the act kernel (or any routed job) runs.
            let gu = pool;
            let downs = pool;
            let acts = pool + a16(((2 * topk + 2) * ff).max((topk + 1) * n));
            let router = acts;
            let moe_end = acts + a16((topk + 1) * ff);
            let total = moe_end.max(gr_end).max(ple_end).max(gdn_end).max(qsa_end);
            WsOff {
                r, xn, xq, gate, lo, inject, mixed, block_out, qkv, z, alpha,
                beta_raw, dec, beta, h, gy, router, gu, acts, downs, weights,
                g_gate, ple_emb, ple_key, ple_value, ple_key_n, ple_query_n,
                ple_gated, ple_normed, qsa_qfull, qsa_qn, qsa_iq, qsa_attn,
                qsa_kf, qsa_vf, qsa_ikf, bases, cpu_partial,
                total,
            }
        };
        // Prefill chunk arena sized at load time: HAOMANA_PREFILL_BATCH sets
        // the slot count (default PREFILL_MAX_BATCH, up to 4096). Larger chunks
        // amortise the expert working set and routing round trips over many
        // more tokens, but the arena is ~138 KiB per slot (~553 MiB at 4096),
        // so a prompt-length hint sizes it to the prompt instead: short
        // prompts (<= 1024 tokens) keep a 1024-slot arena and hand the spare
        // ~400 MiB to the expert cache, while long prompts still get 4096.
        let prefill_batch: usize = match std::env::var("HAOMANA_PREFILL_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(v) => v,
            None => match prefill_hint {
                Some(len) => len.max(1).next_power_of_two().clamp(1024, PREFILL_MAX_BATCH),
                None => PREFILL_MAX_BATCH,
            },
        }
        .clamp(1, 8192);
        let wsb_base = be
            .alloc_device(ws_off.total * prefill_batch * 4)
            .map_err(|e| format!("alloc prefill workspace ({} KiB): {e}", ws_off.total * prefill_batch * 4 / 1024))?;
        eprintln!(
            "[gpu] prefill batch: {} slots, workspace {:.1} MiB{}",
            prefill_batch,
            (ws_off.total * prefill_batch * 4) as f64 / 1048576.0,
            prefill_hint.map(|n| format!(" (prompt {n} tokens)")).unwrap_or_default()
        );
        let split_partial = be
            .alloc_device(16 * prefill_batch * 256 * 4)
            .map_err(|e| format!("alloc split-k partial: {e}"))?;
        let gg_scratch_bytes = 48usize * 1024 * 1024;
        let gg_scratch = be
            .alloc_device(gg_scratch_bytes)
            .map_err(|e| format!("alloc gg bf16 scratch: {e}"))?;
        let gg_off_dev = be.alloc_device(16).map_err(|e| format!("alloc gg offsets: {e}"))?;
        let gg_off_pinned = be.alloc_host_pinned(16).map_err(|e| format!("alloc gg pinned: {e}"))?;
        let moe_w_dev = be
            .alloc_device(prefill_batch * topk * 4)
            .map_err(|e| format!("alloc moe routing weights: {e}"))?;
        let pinned_ple_mt = be
            .alloc_host_pinned(prefill_batch * n * 4)
            .map_err(|e| format!("alloc pinned ple staging: {e}"))?;
        let pinned_ple_dec = be
            .alloc_host_pinned(n * 4)
            .map_err(|e| format!("alloc pinned ple decode slot: {e}"))?;
        let moe_mega_bar = be
            .alloc_device(256)
            .map_err(|e| format!("alloc moe mega barrier: {e}"))?;
        let zbar = [0u8; 256];
        be.copy_h2d_async(moe_mega_bar, zbar.as_ptr(), 256)
            .map_err(|e| format!("zero moe mega barrier: {e}"))?;
        let moe_mega_hflag = be
            .alloc_host_pinned(64)
            .map_err(|e| format!("alloc moe mega hflag: {e}"))?;
        unsafe {
            std::ptr::write_bytes(moe_mega_hflag as *mut u8, 0, 64);
        }
        be.sync_inner().map_err(|e| format!("sync moe mega barrier: {e}"))?;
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
        let pinned_router_mt = be
            .alloc_host_pinned(prefill_batch * cfg.n_expert * 4)
            .map_err(|e| format!("alloc pinned_router_mt: {e}"))?;
        let router_mt_dev = be
            .alloc_device(prefill_batch * cfg.n_expert * 4)
            .map_err(|e| format!("alloc router_mt_dev: {e}"))?;
        let pinned_mixed_mt = be
            .alloc_host_pinned(prefill_batch * n * 4)
            .map_err(|e| format!("alloc pinned_mixed_mt: {e}"))?;
        let pinned_bases_mt = be
            .alloc_host_pinned(prefill_batch * topk * 8)
            .map_err(|e| format!("alloc pinned_bases_mt: {e}"))?;
        let pinned_weights_mt = be
            .alloc_host_pinned(prefill_batch * topk * 4)
            .map_err(|e| format!("alloc pinned_weights_mt: {e}"))?;
        let pinned_partial_mt = be
            .alloc_host_pinned(prefill_batch * n * 4)
            .map_err(|e| format!("alloc pinned_partial_mt: {e}"))?;
        let moe_mt_pin = be
            .alloc_host_pinned(512)
            .map_err(|e| format!("alloc moe_mt_pin: {e}"))?;
        let moe_mt_dev = be
            .alloc_device(512)
            .map_err(|e| format!("alloc moe_mt_dev: {e}"))?;
        let qsa_score_row = max_bid + 2;
        let qsa_width_cap = if cfg.idx_top_k > 0 {
            cfg.idx_top_k + cfg.idx_block.max(1) - 1
        } else {
            0
        };
        // The sparse-prefill indexer scores are [tokens][max_bid+2] f32; at
        // 128K context a full chunk (4096 tokens) would need 537 MB device +
        // 537 MB pinned. Process the chunk in token sub-batches of at most
        // QSA_SCORE_BUF_BYTES and size the buffers for that sub-batch.
        let qsa_score_sb = if qsa_score_row > 0 {
            (QSA_SCORE_BUF_BYTES / (qsa_score_row * 4)).max(1).min(prefill_batch)
        } else {
            1
        };
        let (qsa_scores_mt, qsa_ids_mt, pinned_scores_mt, pinned_ids_mt) = if qsa_width_cap > 0 {
            (
                be.alloc_device(qsa_score_sb * qsa_score_row * 4)
                    .map_err(|e| format!("alloc qsa_scores_mt: {e}"))?,
                be.alloc_device(prefill_batch * qsa_width_cap * 4)
                    .map_err(|e| format!("alloc qsa_ids_mt: {e}"))?,
                be.alloc_host_pinned(qsa_score_sb * qsa_score_row * 4)
                    .map_err(|e| format!("alloc pinned_scores_mt: {e}"))?,
                be.alloc_host_pinned(prefill_batch * qsa_width_cap * 4)
                    .map_err(|e| format!("alloc pinned_ids_mt: {e}"))?,
            )
        } else {
            (0, 0, 0, 0)
        };
        let max_uses = prefill_batch * topk;
        // 16 token slots per expert-major job for the SLM XMX MoE kernels
        // (8 for the scalar grouped kernels): one weight decode serves the
        // whole job.
        let ptr_entries = max_uses * 16;
        let ptr_bytes = ptr_entries * 8;
        let base_bytes = max_uses * 8;
        let job_meta_bytes = max_uses * 4;
        let use_total = 5 * ptr_bytes + base_bytes + job_meta_bytes;
        let moe_use_pinned = be
            .alloc_host_pinned(use_total)
            .map_err(|e| format!("alloc moe_use_pinned: {e}"))?;
        let mut moe_use_dev = [0u64; 7];
        for i in 0..5 {
            moe_use_dev[i] = be
                .alloc_device(ptr_bytes)
                .map_err(|e| format!("alloc moe_use_dev[{i}]: {e}"))?;
        }
        moe_use_dev[5] = be
            .alloc_device(base_bytes)
            .map_err(|e| format!("alloc moe_use_dev[5]: {e}"))?;
        moe_use_dev[6] = be
            .alloc_device(job_meta_bytes)
            .map_err(|e| format!("alloc moe_use_dev[6]: {e}"))?;
        let moe_meta_pinned = be
            .alloc_host_pinned(prefill_batch * 4)
            .map_err(|e| format!("alloc moe_meta_pinned: {e}"))?;
        let moe_meta_dev = be
            .alloc_device(prefill_batch * 4)
            .map_err(|e| format!("alloc moe_meta_dev: {e}"))?;
        let moe_base_b_pinned = be
            .alloc_host_pinned(max_uses * 8)
            .map_err(|e| format!("alloc moe_base_b_pinned: {e}"))?;
        let moe_base_b_dev = be
            .alloc_device(max_uses * 8)
            .map_err(|e| format!("alloc moe_base_b_dev: {e}"))?;
        let moe_up_pinned = be
            .alloc_host_pinned(max_uses * 8)
            .map_err(|e| format!("alloc moe_up_pinned: {e}"))?;
        let moe_up_dev = be
            .alloc_device(max_uses * 8)
            .map_err(|e| format!("alloc moe_up_dev: {e}"))?;
        // Streaming MoE layer buffer: all experts' gate/up + down slices.
        let stream_gu_max = expert_info
            .iter()
            .map(|i| i.gate_bytes + i.up_bytes)
            .max()
            .unwrap_or(0);
        let stream_dn_max = expert_info
            .iter()
            .map(|i| i.down_bytes)
            .max()
            .unwrap_or(0);
        let stream_layer_bytes = cfg.n_expert * (stream_gu_max + stream_dn_max);
        // Two VRAM banks and two pinned staging banks (ping-pong by layer
        // parity so the next layer's prefetch overlaps the previous layer's
        // MoE kernels and this layer's dense compute). They are allocated
        // lazily on the first large prefill chunk and released when prefill
        // finishes (see stream_alloc / stream_free), so a load that only
        // decodes does not hold the ~0.9 GiB VRAM + ~0.9 GiB pinned staging.
        let (stream_vram, stream_pinned) = (0u64, 0u64);

        // P1.2 batch descriptors (static per layer; QSA K/V/raw use y_pos_stride*pos).
        // y pointers are also kept host-side: the kernel receives them as pointer
        // arguments (see hm_gemv_batch).
        let mk_batch = |descs: &[BatchDesc], max_n: usize| -> Result<BatchRef, String> {
            let buf = upload_descs(&be, descs)?;
            let ys: Vec<u64> = descs.iter().map(|d| d.y).collect();
            let mut br = BatchRef::new(buf, max_n, &ys);
            br.oks = descs.iter().all(esimd_batch_desc_ok);
            for (i, d) in descs.iter().take(8).enumerate() {
                br.tys[i] = d.ty;
                br.ns[i] = d.n;
            }
            Ok(br)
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
                (AttnW::Qsa { q, k, v, o: _, iq, ik }, Some(qd)) => {
                    let (kdst, vdst, kstr) = if kv_quant == 0 {
                        (qd.k_cache, qd.v_cache, (nkv * hd * 4) as u32)
                    } else {
                        (ws.qsa_kf, ws.qsa_vf, 0u32)
                    };
                    Some(mk_batch(
                        &[
                            desc_of(&q, ws.mixed, ws.qsa_qfull, 0, 0.0, 0),
                            desc_of(&k, ws.mixed, kdst, 0, 0.0, kstr),
                            desc_of(&v, ws.mixed, vdst, 0, 0.0, kstr),
                            desc_of(&iq, ws.mixed, ws.qsa_iq, 0, 0.0, 0),
                            desc_of(&ik, ws.mixed, ws.qsa_ikf, 0, 0.0, 0),
                        ],
                        8192,
                    )?)
                }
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
        let fld_base = |b: usize, off: usize| wsb_base + (b * ws_off.total + off) as u64 * 4;
        let mut ple_descs = Vec::with_capacity(2 * prefill_batch);
        match &ple {
            Some(p) => {
                for b in 0..prefill_batch {
                    ple_descs.push(desc_of(&p.key, fld_base(b, ws_off.ple_emb), fld_base(b, ws_off.ple_key), 0, 0.0, 0));
                    ple_descs.push(desc_of(&p.value, fld_base(b, ws_off.ple_emb), fld_base(b, ws_off.ple_value), 0, 0.0, 0));
                }
            }
            None => {
                for _ in 0..(2 * prefill_batch) {
                    ple_descs.push(BatchDesc::default());
                }
            }
        }
        let prefill_ple_desc = upload_descs(&be, &ple_descs)?;
        let prefill_ple_ok = ple_descs.iter().all(|d| d.n == 0 || esimd_batch_desc_ok(d));
        let mut router_descs = Vec::with_capacity(cfg.n_layer * prefill_batch);
        for layer in 0..cfg.n_layer {
            for b in 0..prefill_batch {
                router_descs.push(desc_of(
                    &layers[layer].moe.router,
                    fld_base(b, ws_off.mixed),
                    fld_base(b, ws_off.router),
                    0,
                    0.0,
                    0,
                ));
            }
        }
        let prefill_router_desc = upload_descs(&be, &router_descs)?;
        let prefill_router_ok = router_descs.iter().all(esimd_batch_desc_ok);
        let mut qsa_descs = Vec::with_capacity(cfg.n_layer * 2 * prefill_batch);
        for layer in 0..cfg.n_layer {
            match layers[layer].attn {
                AttnW::Qsa { iq, ik, .. } => {
                    for b in 0..prefill_batch {
                        qsa_descs.push(desc_of(&iq, fld_base(b, ws_off.mixed), fld_base(b, ws_off.qsa_iq), 0, 0.0, 0));
                        qsa_descs.push(desc_of(&ik, fld_base(b, ws_off.mixed), 0, 0, 0.0, 0));
                    }
                }
                _ => {
                    for _ in 0..(2 * prefill_batch) {
                        qsa_descs.push(BatchDesc::default());
                    }
                }
            }
        }
        let prefill_qsa_desc = upload_descs(&be, &qsa_descs)?;
        let prefill_qsa_ok = qsa_descs.iter().all(|d| d.n == 0 || esimd_batch_desc_ok(d));
        let desc_bytes_total = (ple_descs.len() + router_descs.len() + qsa_descs.len())
            * std::mem::size_of::<BatchDesc>();
        // Device bytes of the load-time prefill buffer set (the 17 managed
        // cells + descriptors). Credited to `reclaim_bytes` when the set is
        // released after prefill, so the freed VRAM grows the expert cache.
        let prefill_dev_init = ws_off.total * prefill_batch * 4
            + 16 * prefill_batch * 256 * 4
            + 48 * 1024 * 1024
            + 16
            + prefill_batch * topk * 4
            + prefill_batch * cfg.n_expert * 4
            + if qsa_width_cap > 0 {
                qsa_score_sb * qsa_score_row * 4 + prefill_batch * qsa_width_cap * 4
            } else {
                0
            };

        mem_prof("dense uploaded");
        // Optional MTP draft layer (weights + KV + rollback snapshots).
        let mut mtp_dev: Option<mtp::MtpDev> = None;
        let mut mtp_extra = 0usize;
        if let Some(dir) = mtp_dir.as_ref() {
            let t = Instant::now();
            let max_drafts = max_drafts.clamp(1, MTP_MAX_ROWS - 1);
            let (mut dev, mut bytes) =
                mtp::load_mtp(&be, &cfg, max_ctx, max_drafts, prefill_batch, &layers, ws.ple_ring, rope_inv, dir, kv_quant)?;
            bytes += dev.attach_short_head(&be, &head, &cfg);
            eprintln!(
                "[gpu] MTP draft layer: {} ({} MiB resident, drafts={}) in {:.2}s",
                dir.display(),
                bytes / 1048576,
                max_drafts,
                t.elapsed().as_secs_f32()
            );
            mtp_extra = bytes;
            // DFlash2 provides the drafts itself; only the MTP verify buffers
            // (snapshots + logits + argmax ids) are needed, so free the ~1 GiB
            // of unused MTP draft weights to give the VRAM back to the expert cache.
            if dflash_dir.is_some() {
                let freed = dev.release_draft_weights(&be);
                if freed > 0 {
                    eprintln!("[gpu] DFlash mode: freed {} MiB of unused MTP draft weights", freed / 1048576);
                    mtp_extra = mtp_extra.saturating_sub(freed);
                }
            }
            mtp_dev = Some(dev);
        }

        mem_prof("mtp loaded");
        // Optional DFlash2 block-parallel draft model.
        let mut dflash_dev: Option<dflash::DflashDev> = None;
        let mut dflash_extra = 0usize;
        if let Some(dir) = dflash_dir.as_ref() {
            let t = Instant::now();
            let (dev, bytes) = dflash::load_dflash(&be, &cfg, hc_dim, dir)?;
            eprintln!(
                "[gpu] DFlash2 draft: {} ({} MiB resident, block={}) in {:.2}s",
                dir.display(),
                bytes / 1048576,
                dev.block,
                t.elapsed().as_secs_f32()
            );
            dflash_dev = Some(dev);
            dflash_extra = bytes;
        }

        // Expert VRAM cache: keep the total resident working set (~8.9 GiB with
        // 4352 slots) inside the WDDM residency budget; past ~9 GiB the driver
        // starts evicting dense weights to shared system memory (the 417 MB
        // Q6_K head GEMV was measured 4.5 ms resident vs 26 ms evicted).
        // Temporary scratch slots so a layer's miss experts can be computed on
        // the GPU (grouped with resident hits, sharing weights across tokens)
        // instead of the CPU; the pinned mirror stages mmap -> pinned -> VRAM.
        let gpu_miss_slots: usize = std::env::var("HAOMANA_GPU_MISS_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(64);
        let tmp_bytes = gpu_miss_slots * slot_bytes;
        let (dev_tmp, pinned_tmp) = if tmp_bytes > 0 {
            let dt = be
                .alloc_device(tmp_bytes)
                .map_err(|e| format!("alloc gpu miss slots ({tmp_bytes} B): {e}"))?;
            let pt = be
                .alloc_host_pinned(tmp_bytes)
                .map_err(|e| format!("alloc gpu miss pinned ({tmp_bytes} B): {e}"))?;
            (dt, pt)
        } else {
            (0u64, 0u64)
        };
        // Per-token prefill workspace arena and its scratch companions: these
        // grow with `prefill_batch` (the 4096-slot arena is ~553 MiB), so they
        // must be part of the budget or a large chunk leaves no room for the
        // QSA KV growth and the engine fails with out-of-device-memory.
        let ws_arena_bytes = (ws_off.total * prefill_batch * 4
            + 16 * prefill_batch * 256 * 4
            + gg_scratch_bytes
            + prefill_batch * topk * 4
            + if qsa_width_cap > 0 {
                qsa_score_sb * qsa_score_row * 4 + prefill_batch * qsa_width_cap * 4
            } else {
                0
            }) as u64;
        let rope_tab_bytes = (max_ctx * (cfg.n_rot / 2) * 2 * 4) as u64;
        let extra = (96u64 + 48) * 1024 * 1024
            + rope_tab_bytes
            + ws_arena_bytes
            + mtp_extra as u64
            + dflash_extra as u64
            + tmp_bytes as u64
            + stream_layer_bytes as u64 // count one layer bank; the ping-pong second bank uses headroom
            + (max_uses as u64) * 16; // states + ws + small weights + logits + bf16 scratch (+ MTP/DFlash/GPU miss temp + stream band scratch)
        // The QSA KV cache is allocated lazily at `kv_ctx` tokens and grows out
        // of the expert cache pool (see ensure_qsa_kv_capacity), so the full
        // context's KV bytes are NOT free at load time: the f32->quant saving
        // only materialises as the context fills. Crediting it up front
        // overcommits the device (rk4v4 at 128K credited 4.6 GiB and tripped
        // device-lost during prefill). The only credit handed out is the
        // capped lazy-KV credit below.
        let qsa_n = qsa_devs.iter().filter(|d| d.is_some()).count();
        // Lazy QSA KV/raw caches allocate only `kv_ctx` tokens initially, so
        // the capacity not yet allocated becomes extra expert cache slots.
        let kv_reclaim: usize = {
            let f32_kv_per_tok = nkv * hd * 2 * 4;
            let q_kv_per_tok = if kv_quant == 1 {
                nkv * hd * 2 + nkv * (hd / 64) * 2 * 2
            } else if kv_quant == 2 {
                nkv * hd + nkv * (hd / 64) * 2 * 2 + nkv * (hd / 32) * 18
            } else if kv_quant == 3 {
                nkv * (hd + (hd / 64) * 2 + (hd / 32) * 2)
            } else {
                f32_kv_per_tok
            };
            let raw_per_tok = idim * 2;
            let pooled_per_tok = idim * 2 / cfg.idx_block.max(1);
            (q_kv_per_tok + raw_per_tok + pooled_per_tok)
                .saturating_mul(max_ctx.saturating_sub(kv_ctx))
                .saturating_mul(qsa_n)
        };
        let cache_lfu = !cache_lru && env_flag("HAOMANA_CACHE_LFU", true);
        // Per-layer slot partition for LFU with an optional shared overflow
        // pool (`HAOMANA_CACHE_POOL` percent of slots). The pool is chunked
        // (16 slots per device allocation) so QSA KV growth can release tail
        // chunks back to the driver.
        let mut cache_pool_pct: usize = if cache_lfu {
            std::env::var("HAOMANA_CACHE_POOL")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(25)
                .min(80)
        } else {
            0
        };
        // The lazy-KV credit is only reclaimable through the pool, so the pool
        // must cover the full credit: otherwise growing the context to
        // max_ctx fails with "expert cache pool is exhausted". At 64K-128K
        // the f32 KV credit can exceed the default 25% pool; enlarge the pool
        // percentage accordingly (still leaving >=1 slot per layer).
        if cache_lfu && kv_reclaim > 0 {
            // The MTP draft K/V cache is lazy too and grows out of the same
            // pool: include its full growth in the pool sizing credit.
            let mtp_kv_credit = if mtp_extra > 0 && dflash_extra == 0 {
                max_ctx.saturating_sub(max_ctx.min(2048)) * 2 * nkv * hd * 4
            } else {
                0
            };
            let reclaim_total = kv_reclaim + mtp_kv_credit;
            let reclaim_cap = if max_ctx <= 16384 {
                // Credit at most the f32 lazy-KV growth (the same overcommit
                // envelope the f32 default has always used), capped at 256 MB.
                (nkv * hd * 2 * 4 + idim * 4 + idim * 4 / cfg.idx_block.max(1))
                    .saturating_mul(max_ctx.saturating_sub(kv_ctx))
                    .saturating_mul(qsa_n)
                    .min(256 * 1024 * 1024)
            } else {
                0
            };
            let avail_est = budget
                .saturating_sub(dense_bytes as u64 + extra)
                .saturating_add(reclaim_cap as u64);
            let want_est = (avail_est / slot_bytes as u64) as usize;
            if want_est > 0 && slot_bytes > 0 {
                let need_pct = (reclaim_total * 100).div_ceil(want_est * slot_bytes) + 1;
                let pct = need_pct.min(95);
                if pct > cache_pool_pct {
                    eprintln!(
                        "[gpu] expert cache pool enlarged to {pct}% to cover the lazy KV credit ({reclaim_total} B)"
                    );
                    cache_pool_pct = pct;
                }
            }
        }
        let kv_reclaim: usize = if cache_pool_pct > 0 {
            kv_reclaim
        } else {
            0
        };
        // The lazy-KV credit lets the pool grow slots that will be freed as
        // the context grows; cap how much of it is handed out up front so
        // long-context loads do not overcommit the device (6500 budget +
        // desktop + 1.45 GB credit at 32K tripped device-lost during prefill).
        // The lazy-KV credit is only safe while it is small relative to the
        // budget headroom: it is repaid by pool slots freed as the context
        // grows, but any part not repaid by the time the context reaches
        // max_ctx stays committed on top of the budget (observed device-lost
        // at 18K+ with an 800 MB credit). Cap it at 256 MB.
        // No overcommit at long contexts (>16K): the lazy-KV credit let the
        // pool allocate slots that are only repaid as the context grows, and
        // at 18K+ MTP the unrepaid part pushed the process over the WDDM
        // budget (device-lost during draft decode). Keep the credit for the
        // common <=16K case only.
        let reclaim_credit = if max_ctx <= 16384 {
            // Same overcommit envelope as the f32 default path: the lazy KV
            // credit is repaid by pool slots freed as the context grows.
            (nkv * hd * 2 * 4 + idim * 4 + idim * 4 / cfg.idx_block.max(1))
                .saturating_mul(max_ctx.saturating_sub(kv_ctx))
                .saturating_mul(qsa_n)
                .min(256 * 1024 * 1024)
        } else {
            0
        };
        let avail = budget
            .saturating_sub(dense_bytes as u64 + extra)
            .saturating_add(reclaim_credit as u64);
        // Finer granularity (16 slots) recovers the slack the old 256-slot
        // rounding discarded (up to ~18% of the cache at the 6500 MiB budget).
        let mut want = ((avail / slot_bytes as u64) as usize / 16) * 16;
        let mut cache_slots = 0usize;
        let mut dev_cache = 0u64;
        let mut dev_pool_chunks: Vec<u64> = Vec::new();
        let mut cache_layer_start = Vec::new();
        let mut cache_layer_quota = Vec::new();
        let mut cache_pool_start = 0usize;
        while want >= 64 {
            let n_layer = cfg.n_layer.max(1);
            let (starts, quotas, pstart) = if cache_pool_pct == 0 {
                let base = want / n_layer;
                let rem = want % n_layer;
                let mut starts = Vec::with_capacity(n_layer);
                let mut quotas = Vec::with_capacity(n_layer);
                let mut acc = 0usize;
                for l in 0..n_layer {
                    let q = base + usize::from(l < rem);
                    starts.push(acc);
                    quotas.push(q);
                    acc += q;
                }
                (starts, quotas, want)
            } else {
                let base = (want * (100 - cache_pool_pct) / 100 / n_layer).max(1);
                let starts = (0..n_layer).map(|l| l * base).collect::<Vec<_>>();
                let quotas = vec![base; n_layer];
                let pool_start = (n_layer * base).min(want);
                (starts, quotas, pool_start)
            };
            let main_bytes = (pstart * slot_bytes).max(1);
            let main = match be.alloc_device(main_bytes) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[gpu] expert cache alloc {pstart} base slots failed: {e}");
                    want = want.saturating_sub(16);
                    continue;
                }
            };
            let mut chunks: Vec<u64> = Vec::new();
            let mut remaining = want.saturating_sub(pstart);
            let mut ok = true;
            while remaining > 0 {
                let cs = remaining.min(CACHE_POOL_CHUNK);
                match be.alloc_device(cs * slot_bytes) {
                    Ok(cp) => {
                        chunks.push(cp);
                        remaining -= cs;
                    }
                    Err(e) => {
                        eprintln!("[gpu] expert cache pool alloc failed: {e}");
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                cache_slots = want;
                dev_cache = main;
                dev_pool_chunks = chunks;
                cache_layer_start = starts;
                cache_layer_quota = quotas;
                cache_pool_start = pstart;
                break;
            }
            for c in chunks {
                let _ = be.free(c);
            }
            let _ = be.free(main);
            want = want.saturating_sub(16);
        }
        if cache_slots == 0 {
            return Err("cannot allocate any expert cache slots".into());
        }
        let cache_pool_end = Cell::new(cache_slots);

        let cache_map = RefCell::new(HashMap::new());
        let cache_slot_key = RefCell::new(vec![None; cache_slots]);
        let cache_ref = RefCell::new(vec![false; cache_slots]);
        let cache_inflight = RefCell::new(vec![false; cache_slots]);
        let cache_hand = Cell::new(0usize);
        let cache_free = RefCell::new((0..cache_slots as u32).collect::<Vec<u32>>());
        let cache_prev = RefCell::new(vec![LRU_NIL; cache_slots]);
        let cache_next = RefCell::new(vec![LRU_NIL; cache_slots]);
        let cache_margin = std::env::var("HAOMANA_CACHE_MARGIN")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(1);
        let cache_freq = RefCell::new(vec![0u32; cfg.n_layer * cfg.n_expert]);
        let pf_recency = RefCell::new(PfRecency::new(cfg.n_layer, cfg.n_expert));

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
        let mtp_enabled = mtp_dev.is_some();
        let mut m = GpuModel {
            model,
            be,
            layers,
            batches,
            batch_gr_out,
            batch_ple,
            prefill_ple_desc: Cell::new(prefill_ple_desc),
            prefill_router_desc: Cell::new(prefill_router_desc),
            prefill_qsa_desc: Cell::new(prefill_qsa_desc),
            prefill_ple_ok: Cell::new(prefill_ple_ok),
            prefill_router_ok: Cell::new(prefill_router_ok),
            prefill_qsa_ok: Cell::new(prefill_qsa_ok),
            qsa_devs: RefCell::new(qsa_devs),
            qsa_kv_ctx: Cell::new(kv_ctx),
            qsa_kv_base: kv_ctx,
            mtp_drafts: max_drafts,
            host_kv,
            qsa_kv16_upto: RefCell::new(vec![0usize; cfg.n_layer]),
            rope_inv,
            rope_tab,
            expert_info,
            host_pool,
            host_pool_chunks,
            host_pool_chunk_slots,
            host_pool_pinned_slots,
            host_pool_anon,
            host_pool_anon_buf,
            host_pool_slots,
            host_pool_thread,
            host_pool_stop,
            head,
            out_hc_norm,
            out_hc_down,
            out_hc_up,
            ple,
            ws,
            wsb_base: Cell::new(wsb_base),
            ws_off,
            prefill_batch,
            split_partial: Cell::new(split_partial),
            gg_scratch: Cell::new(gg_scratch),
            gg_scratch_bytes: gg_scratch_bytes as u64,
            gg_off_dev: Cell::new(gg_off_dev),
            gg_off_pinned: Cell::new(gg_off_pinned),
            gg_off_m: Cell::new(usize::MAX),
            moe_w_dev: Cell::new(moe_w_dev),
            pinned_ple_mt: Cell::new(pinned_ple_mt),
            pinned_ple_dec,
            moe_mega_bar,
            moe_mega_hflag,
            moe_mega_gen: Cell::new(0),
            moe_mega_grid: std::env::var("HAOMANA_MOE_MEGA_GRID")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(32)
                .clamp(1, 36),
            moe_mega_spins: std::env::var("HAOMANA_MOE_MEGA_SPINS")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(50_000_000),
            // Opt-in: default decode is dominated by CPU-expert latency, so
            // the fused MoE mega-kernel measured ~1 ms/token slower there;
            // enable with HAOMANA_MOE_MEGA=1 for GPU-only decoding.
            moe_mega_on: std::env::var("HAOMANA_MOE_MEGA")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
                .unwrap_or(false),
            gr_upmix_r: match std::env::var("HAOMANA_GR_UPMIX").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
                Some(v) => v,
                None => 2,
            },
            batch_mode: Cell::new(false),
            batch_route_slot: Cell::new(0),
            batch_routes: RefCell::new(Vec::new()),
            pinned_router,
            pinned_bases,
            pinned_cpu_partial,
            pinned_mixed,
            pinned_r,
            pinned_logits,
            pinned_seq,
            pinned_scores,
            qsa_scores_mt: Cell::new(qsa_scores_mt),
            qsa_ids_mt: Cell::new(qsa_ids_mt),
            qsa_dec_part,
            qsa_rk4_lut,
            pinned_scores_mt: Cell::new(pinned_scores_mt),
            pinned_ids_mt: Cell::new(pinned_ids_mt),
            qsa_score_row,
            qsa_score_sb,
            qsa_width_cap,
            pinned_router_mt: Cell::new(pinned_router_mt),
            router_mt_dev: Cell::new(router_mt_dev),
            pinned_mixed_mt: Cell::new(pinned_mixed_mt),
            pinned_bases_mt: Cell::new(pinned_bases_mt),
            pinned_weights_mt: Cell::new(pinned_weights_mt),
            pinned_partial_mt: Cell::new(pinned_partial_mt),
            moe_mt_pin,
            moe_mt_dev,
            moe_use_pinned,
            moe_use_dev,
            moe_meta_pinned,
            moe_meta_dev,
            moe_base_b_pinned,
            moe_base_b_dev,
            moe_up_pinned,
            moe_up_dev,
            stream_vram: Cell::new(stream_vram),
            stream_pinned: Cell::new(stream_pinned),
            stream_layer_bytes,
            stream_job: RefCell::new(None),
            stream_res_slots: RefCell::new(Vec::new()),
            pool_shrink_gen: Cell::new(0),
            stream_bank_gen: Cell::new(0),
            stream_bank_slot: RefCell::new(Vec::new()),
            stream_copy_ids: RefCell::new(Vec::new()),
            stream_bank_count: Cell::new(0),
            prev_layer_routed: RefCell::new(Vec::new()),
            spec_job: RefCell::new(None),
            spec_ids: RefCell::new(Vec::new()),
            spec_layer: Cell::new(usize::MAX),
            spec_dma_layer: Cell::new(usize::MAX),
            bank_spec_ids: RefCell::new(Vec::new()),
            bank_spec_layer: Cell::new(usize::MAX),
            pinned_exp,
            _pinned_exp_bytes: pinned_exp_bytes,
            gpu_miss_slots,
            dev_tmp,
            pinned_tmp,
            dense_bytes,
            slot_bytes,
            cache_slots: Cell::new(cache_slots),
            dev_cache,
            cache_map,
            cache_slot_key,
            cache_ref,
            cache_inflight,
            cache_hand,
            cache_lru,
            cache_lfu,
            cache_margin,
            cache_freq,
            swap_every: std::env::var("HAOMANA_CACHE_SWAP_EVERY")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0),
            swap_budget: std::env::var("HAOMANA_CACHE_SWAP_BUDGET")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(4)
                .max(1),
            swap_margin: std::env::var("HAOMANA_CACHE_SWAP_MARGIN")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(1),
            swap_min_freq: std::env::var("HAOMANA_CACHE_SWAP_MIN")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(2),
            pf_recency,
            cache_layer_start,
            cache_layer_quota,
            cache_pool_start,
            cache_pool_end,
            dev_pool_chunks: RefCell::new(dev_pool_chunks),
            cache_free,
            cache_prev,
            cache_next,
            reclaim_bytes: Cell::new(0),
            prefill_dev_bytes: Cell::new(prefill_dev_init),
            buf_rows: Cell::new(prefill_batch),
            desc_bytes: Cell::new(desc_bytes_total),
            cache_grown_bytes: Cell::new(0),
            cache_head: Cell::new(LRU_NIL),
            cache_tail: Cell::new(LRU_NIL),
            cache_hits: Cell::new(0),
            cache_misses: Cell::new(0),
            state_tag: NEXT_STATE_TAG.fetch_add(1, AtomicOrdering::SeqCst),
            quiet: Cell::new(true),
            qsa_max_ctx: max_ctx,
            kv_quant,
            gemv_v1: std::env::var_os("HAOMANA_GEMV_V1")
                .map(|v| !matches!(v.to_string_lossy().as_ref(), "0" | "false" | ""))
                .unwrap_or(false),
            sycl_dense: std::env::var("HAOMANA_SYCL_DENSE")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
                .unwrap_or(true),
            // ESIMD batch GEMV (typed per-run kernels, linear row mapping,
            // per-run K-splits): default on; HAOMANA_SYCL_BATCH=0 falls back
            // to the OpenCL hm_gemv_batch kernel.
            sycl_batch: std::env::var("HAOMANA_SYCL_BATCH")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
                .unwrap_or(true),
            sycl_upmix: std::env::var("HAOMANA_SYCL_UPMIX")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
                .unwrap_or(true),
            sycl_moe: std::env::var("HAOMANA_SYCL_MOE")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off" | ""))
                .unwrap_or(true),
            cpu_expert,
            bus_misses,
            bus_moved: Cell::new(0),
            bus_offered: Cell::new(0),
            admit_threshold,
            admit_max,
            admit_left: Cell::new(admit_max),
            heat: RefCell::new(vec![vec![0u16; cfg.n_expert]; cfg.n_layer]),
            token_count: Cell::new(0),
            pending_staging: RefCell::new(Vec::new()),
            pump_enabled,
            pump_pinned,
            pump_entries: RefCell::new(Vec::new()),
            pump_parity: Cell::new(0usize),
            pump_worker,
            route_order: RefCell::new(Vec::with_capacity(cfg.n_expert)),
            verify_routes: RefCell::new(Vec::new()),
            verify_m: Cell::new(0),
            verify_topk: Cell::new(0),
            verify_capture: Cell::new(false),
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
            mtp: mtp_dev,
            dflash: dflash_dev,
            vram_budget: budget,
            ctx_capacity: max_ctx,
            mtp_enabled: mtp_enabled,
            trim_stop: Arc::new(AtomicBool::new(false)),
            trim_activity: Arc::new(AtomicU64::new(0)),
            trim_active: Arc::new(AtomicUsize::new(0)),
            trim_flag: Arc::new(AtomicBool::new(false)),
            trim_thread: None,
            perf: PerfCounters::new(
                std::env::var_os("HAOMANA_STATS").map(|v| !matches!(v.to_string_lossy().as_ref(), "0" | "false" | "")).unwrap_or(false),
                std::env::var_os("HAOMANA_STATS_VERBOSE").map(|v| !matches!(v.to_string_lossy().as_ref(), "0" | "false" | "")).unwrap_or(false),
            ),
        };
        // Touch the host-pool -> VRAM copy path once during load: the first
        // reservation DMA from the 8 GiB pinned pool otherwise stalls the first
        // token that admits experts by ~220 ms on this driver.
        if !m.host_pool_chunks.is_empty() && m.cache_slots.get() > 0 {
            let _ = m
                .be
                .copy_h2d(m.dev_cache, m.pool_ptr(0) as *const u8, m.slot_bytes);
        } else if m.host_pool != 0 && m.cache_slots.get() > 0 {
            let _ = m
                .be
                .copy_h2d(m.dev_cache, m.host_pool as *const u8, m.slot_bytes);
        }
        // Fault the mmap'd expert pages outside the pinned host pool into the
        // process page tables once at load. Otherwise every CPU miss on a cold
        // expert pays ~0.3-0.4 ms of minor-fault / page-table setup.
        mem_prof("before prefault");
        if env_flag("HAOMANA_PREFAULT_EXPERTS", true) {
            let secs = m.prefault_expert_pages();
            eprintln!("[gpu] pre-faulted out-of-pool expert pages in {:.2}s", secs);
        }
        mem_prof("after prefault");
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
        // After warmup: the dummy forward may have touched the cache through
        // the streaming path; preload resets the cache bookkeeping first.
        if env_flag("HAOMANA_PRELOAD_HOT", true) {
            let t = Instant::now();
            let n = m.preload_hot_cache()?;
            if n > 0 {
                eprintln!(
                    "[gpu] hot expert preload: {} slots ({:.2} GiB) in {:.2}s",
                    n,
                    (n * m.slot_bytes) as f64 / 1073741824.0,
                    t.elapsed().as_secs_f32()
                );
            }
        }
        if env_flag("HAOMANA_HOST_POOL_WAIT", false) {
            if let Some(h) = m.host_pool_thread.take() {
                let _ = h.join();
            }
        }
        mem_prof("load done");
        m.quiet.set(false);
        if env_flag("HAOMANA_TRIM_WS", true) {
            m.start_idle_trimmer();
        }
        Ok(m)
    }

    fn now_ms() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    /// Mark a request as active and wait for any in-progress idle trim.
    /// Returns a guard that clears the active flag and refreshes activity.
    fn op_begin(&self) -> OpGuard {
        let active = Arc::clone(&self.trim_active);
        let flag = Arc::clone(&self.trim_flag);
        active.fetch_add(1, AtomicOrdering::SeqCst);
        while flag.load(AtomicOrdering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        self.trim_activity.store(Self::now_ms(), AtomicOrdering::SeqCst);
        OpGuard {
            active: Arc::clone(&self.trim_active),
            activity: Arc::clone(&self.trim_activity),
        }
    }

    /// Start the background idle working-set trimmer (default on;
    /// `HAOMANA_TRIM_WS=0` disables). Experts are read from mmap'd GGUF pages
    /// that stay in the process working set (Task Manager shows them as used
    /// RAM even though they are file-backed and reclaimable); after
    /// `HAOMANA_TRIM_IDLE_MS` (default 3000 ms) of request-idle time the pages
    /// are unmapped from the process working set back to the OS standby cache
    /// without discarding them.
    fn start_idle_trimmer(&mut self) {
        if self.trim_thread.is_some() {
            return;
        }
        let idle_ms = std::env::var("HAOMANA_TRIM_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(3000);
        // Only trim when the machine is actually short on free RAM: the trim
        // makes the next request re-fault its expert pages (~0.2-0.3 s extra
        // first token; 0.7-1.4 s if the request lands mid-trim), and normal
        // chat leaves 8-10 GiB free. Default: trim only below 15% of physical
        // RAM (min 4 GiB) available. `HAOMANA_TRIM_FREE_MB=0` restores the old
        // always-trim behaviour; a larger value trims earlier.
        let free_threshold_mb: u64 = match std::env::var("HAOMANA_TRIM_FREE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            Some(v) => v,
            None => {
                let (total, _) = phys_mem_bytes();
                (total / 1048576 * 15 / 100).max(4096)
            }
        };
        let stop = Arc::clone(&self.trim_stop);
        let activity = Arc::clone(&self.trim_activity);
        let active = Arc::clone(&self.trim_active);
        let flag = Arc::clone(&self.trim_flag);
        activity.store(Self::now_ms(), AtomicOrdering::SeqCst);
        let h = std::thread::Builder::new()
            .name("hm-idle-trim".into())
            .spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if stop.load(AtomicOrdering::SeqCst) {
                    break;
                }
                let now = Self::now_ms();
                if now.saturating_sub(activity.load(AtomicOrdering::SeqCst)) < idle_ms {
                    continue;
                }
                if active.load(AtomicOrdering::SeqCst) != 0 {
                    continue;
                }
                // Memory-pressure gate (A3): keep the working set warm while
                // free RAM is comfortable; only hand pages back when needed.
                if free_threshold_mb > 0 {
                    let (_, avail) = phys_mem_bytes();
                    if avail / 1048576 >= free_threshold_mb {
                        continue;
                    }
                }
                if flag
                    .compare_exchange(false, true, AtomicOrdering::SeqCst, AtomicOrdering::SeqCst)
                    .is_err()
                {
                    continue;
                }
                if active.load(AtomicOrdering::SeqCst) != 0
                    || Self::now_ms().saturating_sub(activity.load(AtomicOrdering::SeqCst)) < idle_ms
                {
                    flag.store(false, AtomicOrdering::SeqCst);
                    continue;
                }
                if free_threshold_mb > 0 {
                    let (_, avail) = phys_mem_bytes();
                    if avail / 1048576 >= free_threshold_mb {
                        flag.store(false, AtomicOrdering::SeqCst);
                        continue;
                    }
                }
                let (_, avail_before) = phys_mem_bytes();
                let t = Instant::now();
                #[cfg(windows)]
                trim_working_set();
                // One trim per idle period: next trim waits another idle_ms.
                activity.store(Self::now_ms(), AtomicOrdering::SeqCst);
                flag.store(false, AtomicOrdering::SeqCst);
                eprintln!(
                    "[trim] idle trim after {} ms idle (avail {} MiB < threshold {} MiB) took {:.2}s",
                    idle_ms,
                    avail_before / 1048576,
                    free_threshold_mb,
                    t.elapsed().as_secs_f32()
                );
            })
            .ok();
        self.trim_thread = h;
    }

    #[inline]
    fn bar(&self) -> Result<(), String> {
        self.be.append_barrier().map_err(|e| e.to_string())
    }

    /// Prefill GPU timestamp mark (no-op unless HAOMANA_PREFILL_TS is set).
    #[inline]
    fn pts(&self, slot: usize) {
        if PREFILL_TS.with(|c| c.get()) != usize::MAX {
            let _ = self.be.append_timestamp(self.pinned_seq + (slot as u64) * 8);
        }
    }

    fn seq_mark(&self, idx: usize) -> Result<(), String> {
        self.be
            .append_timestamp(self.pinned_seq + (idx as u64) * 8)
            .map_err(|e| format!("timestamp: {e}"))
    }

    /// QSA profiling mark (no-op unless HAOMANA_QSA_PROF is set).
    #[inline]
    fn qm(&self, slot: usize) {
        if QSA_PROF.with(|c| c.get()) {
            let _ = self.be.append_timestamp(self.pinned_seq + (slot as u64) * 8);
        }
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

    /// Grouped split-cell QSA decode attention (8 query heads per kv head
    /// share the K/V row reads). Default on; HAOMANA_QSA_DEC_GRP8=0 falls back
    /// to the per-head kernel.
    #[inline]
    fn cmd_ino_null(&self) -> bool {
        !self.be.has_inorder()
    }

    #[inline]
    fn qsa_dec_grp8(&self) -> bool {
        !matches!(
            std::env::var("HAOMANA_QSA_DEC_GRP8").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        )
    }

    fn enqueue_gemv(&self, w: &DevWeight, x: u64, y: u64) -> Result<(), String> {
        self.enqueue_gemv_flags(w, x, y, 0)
    }

    /// LM head GEMV: uses the XMX-packed Q8 copy when available (plain decode
    /// and prefill), falling back to the raw Q6_K GEMV.
    fn enqueue_head(&self, x: u64, y: u64) -> Result<(), String> {
        let h = &self.head;
        if h.xmx_ptr != 0 && h.k % 32 == 0 && h.k % 16 == 0 {
            let grid_n = h.n.div_ceil(16).max(1) as u32;
            return self
                .be
                .launch_wg(
                    "xmx_q8",
                    &[
                        KernelArg::Ptr(x),
                        KernelArg::Ptr(h.xmx_ptr),
                        KernelArg::Ptr(y),
                        KernelArg::I32(1),
                        KernelArg::I32(h.n as i32),
                        KernelArg::I32(h.k as i32),
                        KernelArg::I32(h.k as i32),
                        KernelArg::I32(h.n as i32),
                        KernelArg::I32(0),
                        KernelArg::F32(0.0),
                    ],
                    [grid_n, 1, 1],
                    1,
                )
                .map_err(|e| format!("head xmx_q8: {e}"));
        }
        self.enqueue_gemv(h, x, y)
    }

    /// GEMV with v2 `flags` (bit0 = round output to bf16). Small matrices and
    /// `HAOMANA_GEMV_V1=1` fall back to the v1 kernel (flags must then be 0).
    fn enqueue_gemv_flags(&self, w: &DevWeight, x: u64, y: u64, flags: u32) -> Result<(), String> {
        // P1-4: single-token GEMV through the XMX DPAS tile kernels.
        //   Q5_K -> xmx_q5k on the raw GGUF blocks (no packed copy needed)
        //   Q8_0 -> xmx_q8 on the packed VNNI copy (requires HAOMANA_XMX=1)
        // Only shapes with enough 16-col tiles (N >= 2048) to fill the GPU.
        if !self.quiet.get()
            && std::env::var_os("HAOMANA_XMX_DECODE").map_or(false, |v| v != "0")
            && w.n >= 2048
        {
            let cand: Option<(&str, u64)> = match w.ty {
                13 if w.k % 256 == 0 => Some(("xmx_q5k", w.ptr)),
                8 if w.xmx_ptr != 0 && w.k % 16 == 0 => Some(("xmx_q8", w.xmx_ptr)),
                _ => None,
            };
            if let Some((kname, wptr)) = cand {
                let grid_n = w.n.div_ceil(16) as u32;
                let args = [
                    KernelArg::Ptr(x),
                    KernelArg::Ptr(wptr),
                    KernelArg::Ptr(y),
                    KernelArg::I32(1),
                    KernelArg::I32(w.n as i32),
                    KernelArg::I32(w.k as i32),
                    KernelArg::I32(w.k as i32),
                    KernelArg::I32(w.n as i32),
                    KernelArg::I32(flags as i32),
                    KernelArg::F32(0.0),
                ];
                if self.be.launch_wg(kname, &args, [grid_n, 1, 1], 1).is_ok() {
                    return Ok(());
                }
            }
        }
        // Plan B Phase 1: ESIMD dense decode GEMV. Enabled by default;
        // `HAOMANA_SYCL_DENSE=0` returns to the OpenCL v2 kernels. Only large
        // matrices that satisfy the 16B-aligned fast path use it (small N is
        // launch-overhead bound where the OpenCL kernel is faster).
        if self.sycl_dense && (x & 15) == 0 {
            if let Some(name) = esimd_single_kernel(w.ty) {
                let bytes = (w.row_bytes as u64) * (w.n as u64);
                let big = match w.ty {
                    8 | 13 => bytes >= 4 * 1024 * 1024,
                    14 => bytes >= 4 * 1024 * 1024,
                    30 => bytes >= 8 * 1024 * 1024,
                    _ => false,
                };
                if big
                    && esimd_aligned(w.ty, w.k)
                    && std::env::var("HAOMANA_GEMV_R2").ok().as_deref() != Some("0")
                    && w.ty == 8
                    && w.n % 2 == 0
                    && w.k % 256 == 0
                    && (w.ptr & 15) == 0
                {
                    // 2-row-per-thread Q8_0 kernel: shares each x chunk across
                    // two weight rows (doubles memory-level parallelism).
                    let grid = (w.n / 2).div_ceil(32).max(1) as u32;
                    return self
                        .be
                        .launch_wg(
                            "esimd_q8_r2",
                            &[
                                KernelArg::Ptr(y),
                                KernelArg::Ptr(x),
                                KernelArg::Ptr(w.ptr),
                                KernelArg::U64((w.n as u64) | ((w.k as u64) << 32)),
                                KernelArg::U32(flags),
                                KernelArg::F32(0.0),
                            ],
                            [grid, 1, 1],
                            32,
                        )
                        .map_err(|e| format!("launch esimd_q8_r2: {e}"));
                }
                if big && esimd_aligned(w.ty, w.k) {
                    let grid = w.n.div_ceil(32).max(1) as u32;
                    return self
                        .be
                        .launch_wg(
                            name,
                            &[
                                KernelArg::Ptr(y),
                                KernelArg::Ptr(x),
                                KernelArg::Ptr(w.ptr),
                                KernelArg::U64((w.n as u64) | ((w.k as u64) << 32)),
                                KernelArg::U32(flags | (1u32 << 8)),
                                KernelArg::F32(0.0),
                            ],
                            [grid, 1, 1],
                            32,
                        )
                        .map_err(|e| format!("launch {name}: {e}"));
                }
            }
        }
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

    /// Launch contiguous same-type runs of a descriptor block through the
    /// compile-time-typed ESIMD batch kernels (`esimd_batch_q8/q5k/q6k/bf16`);
    /// mixed-type runs fall back to the generic `esimd_batch`. `ns` are the
    /// true per-descriptor row counts, so the grid only covers real rows.
    fn launch_esimd_batch_runs(
        &self,
        desc_buf: u64,
        ys: &[u64; 8],
        tys: &[u32],
        ns: &[u32],
        pos: u32,
    ) -> Result<(), String> {
        let y0 = ys[0];
        let g = |a: u64, b: u64| {
            let v = if a == 0 { b } else { a };
            if v == 0 { y0 } else { v }
        };
        let nd = tys.len();
        let typed = |ty: u32| -> Option<&'static str> {
            match ty {
                8 => Some("esimd_batch_q8"),
                13 => Some("esimd_batch_q5k"),
                14 => Some("esimd_batch_q6k"),
                30 => Some("esimd_batch_bf16"),
                _ => None,
            }
        };
        let mut i = 0usize;
        while i < nd {
            let ty = tys[i];
            let mut j = i;
            let mut has_zero = false;
            while j < nd && tys[j] == ty {
                if ns[j] == 0 {
                    has_zero = true;
                }
                j += 1;
            }
            let cnt = j - i;
            let total_n: usize = (i..j).map(|k| ns[k] as usize).sum();
            if total_n > 0 && !has_zero {
                if let Some(name) = typed(ty) {
                    let ks = esimd_batch_ks(ty, total_n);
                    let r2_min = std::env::var("HAOMANA_BATCH_R2_MIN")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(2048);
                    let r2 = std::env::var("HAOMANA_BATCH_R2").ok().as_deref() != Some("0")
                        && ks == 1
                        && total_n >= r2_min
                        && (ty == 8 || ty == 13);
                    if r2 {
                        // 2-row-per-thread variant for large same-type runs.
                        let name2 = if ty == 8 { "esimd_batch_q8_r2" } else { "esimd_batch_q5k_r2" };
                        let pairs: usize = (i..j).map(|k| (ns[k] as usize + 1) / 2).sum();
                        let pack: u64 = (cnt as u64)
                            | (1u64 << 8)
                            | ((pos as u64) << 14)
                            | ((total_n as u64) << 34);
                        let grid = (pairs.div_ceil(32).max(1)) as u32;
                        let mut args = vec![
                            KernelArg::Ptr(desc_buf + (i * 64) as u64),
                            KernelArg::U64(pack),
                        ];
                        for k in 0..8 {
                            let idx = if k < cnt { i + k } else { i };
                            args.push(KernelArg::Ptr(g(ys[idx], y0)));
                        }
                        self.be
                            .launch_wg(name2, &args, [grid, 1, 1], 32)
                            .map_err(|e| format!("{name2}: {e}"))?;
                        i = j;
                        continue;
                    }
                    let rows_per_wg = 32 / ks as usize;
                    let pack: u64 = (cnt as u64)
                        | ((ks as u64) << 8)
                        | ((pos as u64) << 14)
                        | ((total_n as u64) << 34);
                    let grid = (total_n.div_ceil(rows_per_wg).max(1)) as u32;
                    let mut args = vec![
                        KernelArg::Ptr(desc_buf + (i * 64) as u64),
                        KernelArg::U64(pack),
                    ];
                    for k in 0..8 {
                        let idx = if k < cnt { i + k } else { i };
                        args.push(KernelArg::Ptr(g(ys[idx], y0)));
                    }
                    self.be
                        .launch_wg(name, &args, [grid, 1, 1], 32)
                        .map_err(|e| format!("{name}: {e}"))?;
                } else {
                    let ks = 1u32;
                    let pack: u64 = (cnt as u64)
                        | ((ks as u64) << 8)
                        | ((pos as u64) << 14)
                        | ((total_n as u64) << 34);
                    let grid = total_n.div_ceil(32).max(1) as u32;
                    let mut args = vec![
                        KernelArg::Ptr(desc_buf + (i * 64) as u64),
                        KernelArg::U64(pack),
                    ];
                    for k in 0..8 {
                        let idx = if k < cnt { i + k } else { i };
                        args.push(KernelArg::Ptr(g(ys[idx], y0)));
                    }
                    self.be
                        .launch_wg("esimd_batch", &args, [grid, 1, 1], 32)
                        .map_err(|e| format!("esimd_batch: {e}"))?;
                }
            }
            i = j;
        }
        Ok(())
    }

    /// Launch `hm_gemv_batch` on a device descriptor buffer with per-descriptor
    /// y pointers (up to 8), used by the batched prefill BF16 projections.
    /// `tys` / `ns` are the per-descriptor weight type and row count.
    #[allow(clippy::too_many_arguments)]
    fn launch_hm_batch_dyn(
        &self,
        desc_buf: u64,
        ys: &[u64; 8],
        ndesc: usize,
        tys: &[u32],
        ns: &[u32],
        ok: bool,
    ) -> Result<(), String> {
        let y0 = ys[0];
        let g = |a: u64, b: u64| {
            let v = if a == 0 { b } else { a };
            if v == 0 { y0 } else { v }
        };
        if self.sycl_dense && self.sycl_batch && ok && ndesc > 0 && ndesc <= 8 && tys.len() == ndesc && ns.len() == ndesc {
            return self.launch_esimd_batch_runs(desc_buf, ys, tys, ns, 0);
        }
        let max_n = ns.iter().copied().max().unwrap_or(0) as usize;
        self.be
            .launch_wg(
                "hm_gemv_batch",
                &[
                    KernelArg::Ptr(desc_buf),
                    KernelArg::U32(ndesc as u32),
                    KernelArg::U32(0),
                    KernelArg::Ptr(g(ys[0], y0)),
                    KernelArg::Ptr(g(ys[1], y0)),
                    KernelArg::Ptr(g(ys[2], y0)),
                    KernelArg::Ptr(g(ys[3], y0)),
                    KernelArg::Ptr(g(ys[4], y0)),
                    KernelArg::Ptr(g(ys[5], y0)),
                    KernelArg::Ptr(g(ys[6], y0)),
                    KernelArg::Ptr(g(ys[7], y0)),
                ],
                [v2_grid(max_n), ndesc as u32, 1],
                256,
            )
            .map_err(|e| format!("hm_gemv_batch (prefill): {e}"))
    }

    /// Launch descriptors [r0, r1) of a batch through the typed ESIMD runs
    /// (requires sycl_dense && sycl_batch && b.oks).
    fn launch_batch_range(&self, b: &BatchRef, r0: usize, r1: usize, pos: u32) -> Result<(), String> {
        let mut ys = [0u64; 8];
        for k in 0..8 {
            let idx = (r0 + k).min(r1 - 1);
            ys[k] = b.ys[idx];
        }
        let desc_buf = b.desc_buf + (r0 * 64) as u64;
        self.launch_esimd_batch_runs(desc_buf, &ys, &b.tys[r0..r1], &b.ns[r0..r1], pos)
    }

    fn launch_batch(&self, b: &BatchRef, pos: u32) -> Result<(), String> {
        if self.sycl_dense && self.sycl_batch && b.oks && b.ndesc > 0 && b.ndesc <= 8 && b.max_n > 0 {
            let nd = b.ndesc as usize;
            let typed = |ty: u32| -> Option<&'static str> {
                match ty {
                    8 => Some("esimd_batch_q8"),
                    13 => Some("esimd_batch_q5k"),
                    14 => Some("esimd_batch_q6k"),
                    30 => Some("esimd_batch_bf16"),
                    _ => None,
                }
            };
            // Contiguous same-type runs (the decode batches are q8, q5k,
            // q8|q8, ple bf16|bf16) -> compile-time-kind kernels.
            let mut i = 0usize;
            while i < nd {
                let ty = b.tys[i];
                let mut j = i;
                let mut mn = 0usize;
                while j < nd && b.tys[j] == ty {
                    mn = mn.max(b.ns[j] as usize);
                    j += 1;
                }
                let cnt = j - i;
                let total_n: usize = (i..j).map(|k| b.ns[k] as usize).sum();
                if let Some(name) = typed(ty) {
                    let ks = esimd_batch_ks(ty, total_n);
                    // P1-6 dual-row batch kernels: the multi-token launcher
                    // already uses them; bring them to the single-token dense
                    // batches as well (same-type runs >= r2_min rows, ks == 1).
                    let r2_min = std::env::var("HAOMANA_BATCH_R2_MIN")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(2048);
                    let r2 = std::env::var("HAOMANA_BATCH_R2").ok().as_deref() != Some("0")
                        && ks == 1
                        && total_n >= r2_min
                        && (ty == 8 || ty == 13);
                    if r2 {
                        let name2 = if ty == 8 { "esimd_batch_q8_r2" } else { "esimd_batch_q5k_r2" };
                        let pairs: usize = (i..j).map(|k| (b.ns[k] as usize + 1) / 2).sum();
                        let pack: u64 = (cnt as u64)
                            | (1u64 << 8)
                            | ((pos as u64) << 14)
                            | ((total_n as u64) << 34);
                        let grid = (pairs.div_ceil(32).max(1)) as u32;
                        let mut args = vec![
                            KernelArg::Ptr(b.desc_buf + (i * 64) as u64),
                            KernelArg::U64(pack),
                        ];
                        for k in 0..8 {
                            let idx = if k < cnt { i + k } else { i };
                            args.push(KernelArg::Ptr(b.ys[idx]));
                        }
                        self.be
                            .launch_wg(name2, &args, [grid, 1, 1], 32)
                            .map_err(|e| format!("{name2}: {e}"))?;
                        i = j;
                        continue;
                    }
                    let rows_per_wg = 32 / ks as usize;
                    let pack: u64 = (cnt as u64)
                        | ((ks as u64) << 8)
                        | ((pos as u64) << 14)
                        | ((total_n as u64) << 34);
                    let grid = (total_n.div_ceil(rows_per_wg).max(1)) as u32;
                    let mut args = vec![
                        KernelArg::Ptr(b.desc_buf + (i * 64) as u64),
                        KernelArg::U64(pack),
                    ];
                    for k in 0..8 {
                        let idx = if k < cnt { i + k } else { i };
                        args.push(KernelArg::Ptr(b.ys[idx]));
                    }
                    self.be
                        .launch_wg(name, &args, [grid, 1, 1], 32)
                        .map_err(|e| format!("{name}: {e}"))?;
                } else {
                    // Mixed fallback: generic batch kernel for this run.
                    let ks = 1u32;
                    let rows_per_wg = 32 / ks as usize;
                    let pack: u64 = (cnt as u64)
                        | ((ks as u64) << 8)
                        | ((pos as u64) << 14)
                        | ((total_n as u64) << 34);
                    let grid = (total_n.div_ceil(rows_per_wg).max(1)) as u32;
                    let mut args = vec![
                        KernelArg::Ptr(b.desc_buf + (i * 64) as u64),
                        KernelArg::U64(pack),
                    ];
                    for k in 0..8 {
                        let idx = if k < cnt { i + k } else { i };
                        args.push(KernelArg::Ptr(b.ys[idx]));
                    }
                    self.be
                        .launch_wg("esimd_batch", &args, [grid, 1, 1], 32)
                        .map_err(|e| format!("esimd_batch: {e}"))?;
                }
                i = j;
            }
            return Ok(());
        }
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

    // -------------------------------------------------------- prefill batch helpers

    /// Workspace view for prefill slot `b` (shared scratch buffers alias slot 0).
    fn ws_view(&self, b: usize) -> Ws {
        let base = self.wsb_base.get() + (b * self.ws_off.total) as u64 * 4;
        let p = |off: usize| base + off as u64 * 4;
        let o = &self.ws_off;
        Ws {
            r: p(o.r),
            xn: p(o.xn),
            xq: p(o.xq),
            gate: p(o.gate),
            lo: p(o.lo),
            inject: p(o.inject),
            mixed: p(o.mixed),
            block_out: p(o.block_out),
            qkv: p(o.qkv),
            z: p(o.z),
            alpha: p(o.alpha),
            beta_raw: p(o.beta_raw),
            dec: p(o.dec),
            beta: p(o.beta),
            h: p(o.h),
            gy: p(o.gy),
            router: p(o.router),
            gu: p(o.gu),
            acts: p(o.acts),
            downs: p(o.downs),
            weights: p(o.weights),
            g_gate: p(o.g_gate),
            logits: self.ws.logits,
            ple_emb: p(o.ple_emb),
            ple_key: p(o.ple_key),
            ple_value: p(o.ple_value),
            ple_key_n: p(o.ple_key_n),
            ple_query_n: p(o.ple_query_n),
            ple_gated: p(o.ple_gated),
            ple_normed: p(o.ple_normed),
            ple_ring: self.ws.ple_ring,
            qsa_qfull: p(o.qsa_qfull),
            qsa_qn: p(o.qsa_qn),
            qsa_iq: p(o.qsa_iq),
            qsa_attn: p(o.qsa_attn),
            qsa_kf: p(o.qsa_kf),
            qsa_vf: p(o.qsa_vf),
            qsa_ikf: p(o.qsa_ikf),
            qsa_scores: self.ws.qsa_scores,
            qsa_logits: self.ws.qsa_logits,
            qsa_ids: self.ws.qsa_ids,
            bases: p(o.bases),
            cpu_partial: p(o.cpu_partial),
        }
    }

    /// Base device pointer of slot-0 field `off` (for multi-token kernels).
    #[inline]
    fn ws_field0(&self, off: usize) -> u64 {
        self.wsb_base.get() + off as u64 * 4
    }

    /// Launch a multi-token GEMV over `m` token slots (stride = slot floats).
    fn launch_gemv_mt(
        &self,
        ty: u32,
        y: u64,
        x: u64,
        w: &DevWeight,
        flags: u32,
        aux: f32,
        m: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        // Ported Aila/Aurex BF16 grouped GEMM path: dequantise the quantised
        // weight matrix into bf16 scratch and run the 128x256x16 24-KiB-SLM
        // kernel (measured 20-25 TFLOPS in gg_bf16_check). Auto-enabled for
        // large chunks when the SLM prefill path is on (m >= 128); override
        // with HAOMANA_XMX_GG=1 (force >= 8) or =0 (disable).
        let slm_on = std::env::var_os("HAOMANA_XMX_SLM").map_or(true, |v| v != "0");
        let gg_on = match std::env::var("HAOMANA_XMX_GG").ok().as_deref() {
            Some("0") | Some("false") | Some("off") | Some("") => false,
            Some(_) => true,
            None => slm_on && m >= 128,
        };
        // BF16 weights (router, PLE key/value, QSA indexer q/k) are consumed by
        // the grouped GEMM kernel as-is: no dequantise step, the raw [N][K]
        // bf16 rows are exactly W. Only quantised types go through xmx_dequant.
        if !self.quiet.get()
            && gg_on
            && self.gg_scratch.get() != 0
            && m >= 8
            && matches!(ty, 8 | 12 | 13 | 14 | 30)
            && w.ptr != 0
            && w.k % 32 == 0
            && w.n > 0
            && (ty == 30 || (w.n as u64) * (w.k as u64) * 2 <= self.gg_scratch_bytes)
            && x_stride % 4 == 0
            && y_stride % 4 == 0
        {
            if self.gg_off_m.get() != m {
                unsafe {
                    let p = self.gg_off_pinned.get() as *mut i32;
                    *p = 0;
                    *p.add(1) = m as i32;
                }
                self.be
                    .copy_h2d_async(self.gg_off_dev.get(), self.gg_off_pinned.get() as *const u8, 8)
                    .map_err(|e| format!("gg upload offsets: {e}"))?;
                self.bar()?;
                self.gg_off_m.set(m);
            }
            let wsrc = if ty == 30 {
                w.ptr
            } else {
                let chunks = (w.n as u64) * ((w.k / 32) as u64);
                let wgs = ((chunks + 31) / 32).max(1) as u32;
                self.be
                    .launch_wg(
                        "xmx_dequant",
                        &[
                            KernelArg::Ptr(w.ptr),
                            KernelArg::Ptr(self.gg_scratch.get()),
                            KernelArg::I32(w.n as i32),
                            KernelArg::I32((w.k / 32) as i32),
                            KernelArg::I32(w.row_bytes as i32),
                            KernelArg::I32(ty as i32),
                        ],
                        [wgs, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("launch xmx_dequant: {e}"))?;
                self.bar()?;
                self.gg_scratch.get()
            };
            let grid_n = w.n.div_ceil(256);
            let grid_m = m / 128 + 1;
            // BK=32 variant of the grouped BF16 GEMM (one staging barrier per
            // 32 k instead of two); `HAOMANA_XMX_GG32=0` restores BK=16.
            let gg_name = if std::env::var("HAOMANA_XMX_GG32").ok().as_deref() != Some("0") {
                "xmx_gg_bf16_32"
            } else {
                "xmx_gg_bf16"
            };
            self.be
                .launch_wg(
                    gg_name,
                    &[
                        KernelArg::Ptr(x),
                        KernelArg::Ptr(wsrc),
                        KernelArg::Ptr(self.gg_off_dev.get()),
                        KernelArg::Ptr(y),
                        KernelArg::I32(1),
                        KernelArg::I32(m as i32),
                        KernelArg::I32(w.n as i32),
                        KernelArg::I32(w.k as i32),
                        KernelArg::I32(x_stride as i32),
                        KernelArg::I32(y_stride as i32),
                        KernelArg::I32(grid_n as i32),
                        KernelArg::I32(flags as i32),
                        KernelArg::F32(aux),
                    ],
                    [(grid_m * grid_n) as u32, 1, 1],
                    32,
                )
                .map_err(|e| format!("launch xmx_gg_bf16: {e}"))?;
            // Scratch is reused by the next dequant: wait for this GEMM before
            // returning so a following call cannot overwrite W mid-read.
            self.bar()?;
            return Ok(());
        }
        // Small-N, long-K Q8_0 projections (hc down: N=256, K=8192) split K
        // across 16 WGs of the SLM tile kernel and reduce with one launch.
        if !self.quiet.get()
            && m >= 8
            && ty == 8
            && w.n == 256
            && w.k % 512 == 0
            && w.k >= 1024
            && x_stride % 16 == 0
            && y_stride % 16 == 0
            && std::env::var_os("HAOMANA_XMX_SLM").map_or(true, |v| v != "0")
            && std::env::var_os("HAOMANA_XMX_SPLIT").map_or(true, |v| v != "0")
        {
            let splits = 16usize;
            let tiles = (m.div_ceil(64)).max(1);
            self.be
                .launch_wg(
                    "xmx_split_q8",
                    &[
                        KernelArg::Ptr(x),
                        KernelArg::Ptr(w.ptr),
                        KernelArg::Ptr(self.split_partial.get()),
                        KernelArg::I32(m as i32),
                        KernelArg::I32(w.n as i32),
                        KernelArg::I32(w.k as i32),
                        KernelArg::I32(x_stride as i32),
                        KernelArg::I32(splits as i32),
                    ],
                    [(tiles * splits) as u32, 1, 1],
                    32,
                )
                .map_err(|e| format!("launch xmx_split_q8: {e}"))?;
            self.bar()?;
            self.be
                .launch_wg(
                    "hm_splitk_reduce",
                    &[
                        KernelArg::Ptr(y),
                        KernelArg::Ptr(self.split_partial.get()),
                        KernelArg::U32(m as u32),
                        KernelArg::U32(w.n as u32),
                        KernelArg::U32(splits as u32),
                        KernelArg::U32(y_stride as u32),
                        KernelArg::U32(flags),
                        KernelArg::F32(aux),
                    ],
                    [w.n.div_ceil(256) as u32, m as u32, 1],
                    256,
                )
                .map_err(|e| format!("launch hm_splitk_reduce: {e}"))?;
            return Ok(());
        }
        // SLM-tiled XMX dense GEMM (BM=64, BN=256, BK=32, 32-thread WG) for
        // prefill chunks: decodes raw Q5_K / Q8_0 weight blocks straight into
        // shared local memory and reuses each decoded tile across 64 tokens.
        // Opt-in via HAOMANA_XMX_SLM=1 until validated end to end.
        if !self.quiet.get()
            && m >= 8
            && std::env::var_os("HAOMANA_XMX_SLM").map_or(true, |v| v != "0")
            && w.n % 256 == 0
            && w.n >= 512
            && x_stride % 16 == 0
            && y_stride % 16 == 0
        {
            // Q8_0 with N <= 2048 uses the 32-row tile (twice the WG count of
            // the 64-row tile at M=64, which only fills 8/18 cores at N=2048).
            let cand: Option<(&str, u64, usize)> = match ty {
                13 if w.k % 256 == 0 && w.k >= 256 => Some(("xmx_tile_q5k", w.ptr, 64)),
                8 if w.k % 64 == 0 && w.k >= 64 => {
                    if w.n <= 2048 && m >= 16 {
                        Some(("xmx_tile32_q8", w.ptr, 32))
                    } else {
                        Some(("xmx_tile_q8", w.ptr, 64))
                    }
                }
                14 if w.k % 256 == 0 && w.k >= 256 => Some(("xmx_tile_q6k", w.ptr, 64)),
                _ => None,
            };
            if let Some((kname, wptr, rows)) = cand {
                let grid = ((w.n / 256) * m.div_ceil(rows)) as u32;
                let args = [
                    KernelArg::Ptr(x),
                    KernelArg::Ptr(wptr),
                    KernelArg::Ptr(y),
                    KernelArg::I32(m as i32),
                    KernelArg::I32(w.n as i32),
                    KernelArg::I32(w.k as i32),
                    KernelArg::I32(x_stride as i32),
                    KernelArg::I32(y_stride as i32),
                    KernelArg::I32(flags as i32),
                    KernelArg::F32(aux),
                ];
                if self.be.launch_wg(kname, &args, [grid, 1, 1], 32).is_ok() {
                    return Ok(());
                }
            }
        }
        // SYCL/ESIMD XMX (DPAS) path for prefill chunks (M >= 8): Q8_0 dense
        // projections with N >= 1024 use the tiled VNNI packed copy; smaller
        // N or missing XMX support falls back to the multi-token OpenCL GEMV.
        // Opt-in (HAOMANA_XMX=1): DPAS bf16 rounding changes prefill logits
        // slightly versus the f32 GEMV path, so the default stays on the old
        // path to keep MTP-vs-plain outputs bitwise comparable.
        if !self.quiet.get() && m >= 8 && std::env::var_os("HAOMANA_XMX").map_or(false, |v| v != "0") {
            // DPAS tiles: one work-item per 16-col x (8 | 32)-row tile.
            //   Q5_K -> xmx_q5k(_m32) on the raw GGUF blocks (no extra VRAM)
            //   Q8_0 -> xmx_q8(_m32) on the packed VNNI copy (large shapes only)
            // Small tile counts (grid_n * grid_y < 128) starve the GPU: those
            // shapes stay on the OpenCL multi-token kernel below.
            let (rows_per, cand): (usize, Option<(&str, u64)>) = if m >= 64 {
                let k = match ty {
                    13 if w.k % 256 == 0 && w.k >= 512 => Some(("xmx_q5k_m32", w.ptr)),
                    8 if w.xmx_ptr != 0 && w.k % 16 == 0 && w.k >= 16 => Some(("xmx_q8_m32", w.xmx_ptr)),
                    _ => None,
                };
                (32, k)
            } else {
                let k = match ty {
                    13 if w.k % 256 == 0 && w.k >= 512 => Some(("xmx_q5k", w.ptr)),
                    8 if w.xmx_ptr != 0 && w.k % 16 == 0 && w.k >= 16 => Some(("xmx_q8", w.xmx_ptr)),
                    _ => None,
                };
                (8, k)
            };
            if let Some((kname, wptr)) = cand {
                let grid_n = w.n.div_ceil(16).max(1) as u32;
                let grid_y = m.div_ceil(rows_per).max(1) as u32;
                if grid_n.saturating_mul(grid_y) >= 128 {
                    let args = [
                        KernelArg::Ptr(x),
                        KernelArg::Ptr(wptr),
                        KernelArg::Ptr(y),
                        KernelArg::I32(m as i32),
                        KernelArg::I32(w.n as i32),
                        KernelArg::I32(w.k as i32),
                        KernelArg::I32(x_stride as i32),
                        KernelArg::I32(y_stride as i32),
                        KernelArg::I32(flags as i32),
                        KernelArg::F32(aux),
                    ];
                    if self.be.launch_wg(kname, &args, [grid_n * grid_y, 1, 1], 1).is_ok() {
                        return Ok(());
                    }
                }
            }
        }
        // Plan B Phase 1: ESIMD multi-token GEMV for small M (verify windows
        // and small prefill chunks); larger chunks use the XMX/SLM paths above.
        if self.sycl_dense
            && m <= 8
            && w.ptr != 0
            && (x & 15) == 0
            && (y & 15) == 0
            && x_stride % 4 == 0
            && y_stride % 4 == 0
            && esimd_aligned(ty, w.k)
        {
            if let Some(name) = esimd_mt_kernel(ty) {
                let ks = mt_ks(w.n, m);
                let grid = (w.n.div_ceil((32 / ks) as usize) * m.div_ceil(4)).max(1) as u32;
                return self
                    .be
                    .launch_wg(
                        name,
                        &[
                            KernelArg::Ptr(y),
                            KernelArg::Ptr(x),
                            KernelArg::Ptr(w.ptr),
                            KernelArg::U64((w.n as u64) | ((w.k as u64) << 32)),
                            KernelArg::U32(flags | (ks << 8)),
                            KernelArg::F32(aux),
                            KernelArg::U32(m as u32),
                            KernelArg::U32(x_stride as u32),
                            KernelArg::U32(y_stride as u32),
                        ],
                        [grid, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("launch {name}: {e}"));
            }
        }
        let name = match ty {
            30 => "hm_gemv_bf16_mt",
            8 => "hm_gemv_q8_0_mt",
            13 => "hm_gemv_q5_k_mt",
            other => return Err(format!("no multi-token GEMV kernel for ggml type {other}")),
        };
        let grid = (w.n.div_ceil(16)).max(1) as u32;
        // The multi-token kernels handle at most 8 tokens per work-group slice
        // (HM_MT_MAXM); all slices of a chunk run in one launch (grid.y) so the
        // same weight rows are read close together and hit in L2 instead of
        // re-reading the matrix once per 8-token launch.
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
                    KernelArg::F32(aux),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(x_stride as u32),
                    KernelArg::U32(y_stride as u32),
                ],
                [grid, m.div_ceil(8) as u32, 1],
                256,
            )
            .map_err(|e| format!("launch {name}: {e}"))?;
        Ok(())
    }

    // -------------------------------------------------------- device GR kernels

    /// Hyper-connection read on device: optional fused previous write (r update
    /// from block_out/inject) + RMSNorm -> xn/xq -> batch GEMV (down -> lo with
    /// silu/bf16 rounding fused, inject -> inject bf16) -> up GEMV -> mix.
    fn gr_read_core(&self, ws: &Ws, gamma: u64, batch: &BatchRef, w_up: &DevWeight, fuse_write: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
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
        let esimd_up = self.sycl_dense
            && self.sycl_upmix
            && w_up.k == 256
            && n % 8 == 0
            && (hc == 1 || hc == 2 || hc == 4)
            && w_up.ty == 14
            && (ws.lo & 15) == 0
            && (ws.xn & 15) == 0
            && (ws.mixed & 15) == 0;
        if esimd_up {
            // P1-5 GR big kernel: R independent rows per thread (2 or 4) for
            // the Q6_K up matrix (R x weight bytes in flight, R x fewer waves).
            // HAOMANA_GR_UPMIX=0 keeps the 1-row kernel.
            let r: u32 = self.gr_upmix_r;
            let (kname, grid) = if r == 2 || r == 4 {
                let kgs = n.div_ceil(64);
                let per = kgs.div_ceil(r as usize);
                (
                    if r == 2 { "esimd_gr_up_mix2" } else { "esimd_gr_up_mix4" },
                    (8 * per).max(1) as u32,
                )
            } else {
                ("esimd_gr_up_mix", (8 * n.div_ceil(64)).max(1) as u32)
            };
            self.be
                .launch_wg(
                    kname,
                    &[
                        KernelArg::Ptr(ws.mixed),
                        KernelArg::Ptr(ws.lo),
                        KernelArg::Ptr(w_up.ptr),
                        KernelArg::Ptr(ws.xn),
                        KernelArg::U32(n as u32),
                        KernelArg::U32(hc as u32),
                        KernelArg::U32(w_up.ty),
                        KernelArg::U32(1),
                        KernelArg::U32(0),
                        KernelArg::U32(0),
                    ],
                    [grid, 1, 1],
                    32,
                )
                .map_err(|e| format!("{kname}: {e}"))?;
        } else {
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
        }
        self.fm();
        self.bar()?;
        self.fm();
        Ok(())
    }

    fn gr_read_dev(&self, ws: &Ws, layer: usize, ffn: bool, fuse_write: bool) -> Result<(), String> {
        let lw = &self.layers[layer];
        let b = self.batches[layer];
        if ffn {
            self.gr_read_core(ws, lw.hc_ffn_norm, &b.gr_ffn, &lw.hc_ffn_up, fuse_write)
        } else {
            self.gr_read_core(ws, lw.hc_attn_norm, &b.gr_attn, &lw.hc_attn_up, fuse_write)
        }
    }

    fn gr_read_out_dev(&self, fuse_write: bool) -> Result<(), String> {
        self.gr_read_core(&self.ws, self.out_hc_norm, &self.batch_gr_out, &self.out_hc_up, fuse_write)
    }

    /// r[c, d] = bf16(r[c, d] + block_out[d] * 2*sigmoid(inject[c] / hc)).
    fn gr_write_dev(&self, ws: &Ws) -> Result<(), String> {
        let cfg = &self.model.cfg;
        self.be
            .launch(
                "hm_gr_write",
                &[
                    KernelArg::Ptr(ws.r),
                    KernelArg::Ptr(ws.block_out),
                    KernelArg::Ptr(ws.inject),
                    KernelArg::U32(cfg.hidden_size as u32),
                    KernelArg::U32(cfg.hc as u32),
                ],
                [cfg.hc as u32, 1, 1],
            )
            .map_err(|e| format!("hm_gr_write: {e}"))?;
        self.bar()
    }

    // -------------------------------------------------------- device GDN layer

    /// GDN conv + gate + delta-rule step for one token (advances the recurrent
    /// state); called per token in order both by decode and batched prefill.
    fn gdn_recur_dev(&self, layer: usize, ws: &Ws) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let s_dim = cfg.ssm_state;
        let hk = cfg.ssm_k_heads;
        let hv = cfg.ssm_v_heads;
        let conv_c = cfg.ssm_conv_channels;
        let dc = cfg.ssm_d_conv;
        let gd = self.layers[layer].gdn.ok_or_else(|| format!("gdn L{layer}: missing device state"))?;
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
        Ok(())
    }

    /// Batched GDN conv+gate and delta step over `wsbs.len()` chunk tokens:
    /// one launch each (kernels loop tokens in order per channel/head).
    fn gdn_recur_mt(&self, layer: usize, wsbs: &[Ws]) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let s_dim = cfg.ssm_state;
        let hk = cfg.ssm_k_heads;
        let hv = cfg.ssm_v_heads;
        let conv_c = cfg.ssm_conv_channels;
        let dc = cfg.ssm_d_conv;
        let gd = self.layers[layer].gdn.ok_or_else(|| format!("gdn L{layer}: missing device state"))?;
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let ws0 = wsbs[0];
        let ncg = wg(conv_c);
        self.be
            .launch(
                "hm_gdn_conv_gate_mt",
                &[
                    KernelArg::Ptr(ws0.h),
                    KernelArg::Ptr(ws0.qkv),
                    KernelArg::Ptr(gd.conv_state),
                    KernelArg::Ptr(gd.conv_w),
                    KernelArg::U32(conv_c as u32),
                    KernelArg::U32(dc as u32),
                    KernelArg::Ptr(ws0.dec),
                    KernelArg::Ptr(ws0.beta),
                    KernelArg::Ptr(ws0.alpha),
                    KernelArg::Ptr(ws0.beta_raw),
                    KernelArg::Ptr(gd.ssm_a),
                    KernelArg::Ptr(gd.dt),
                    KernelArg::U32(hv as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(stride as u32),
                ],
                [ncg + 1, 1, 1],
            )
            .map_err(|e| format!("hm_gdn_conv_gate_mt: {e}"))?;
        self.bar()?;
        let q_scale = 1.0f32 / (s_dim as f32).sqrt();
        // Three-launch recurrence with no work-group barrier on the token path,
        // bit-identical to hm_gdn_step3_mt; HAOMANA_GDN_MT=3 keeps the
        // single-launch hm_gdn_step3_mt.
        let step5 = !matches!(
            std::env::var("HAOMANA_GDN_MT").as_deref(),
            Ok("3") | Ok("0") | Ok("false")
        );
        let (hk, hv, s_dim, m, stride) = (hk as u32, hv as u32, s_dim as u32, m as u32, stride as u32);
        let (eps, qk_dim) = (cfg.rms_eps, hk * s_dim);
        if step5 {
            self.be
                .launch_wg(
                    "hm_gdn_qk_norm_mt",
                    &[
                        KernelArg::Ptr(ws0.h),
                        KernelArg::F32(eps),
                        KernelArg::U32(qk_dim),
                        KernelArg::U32(hk),
                        KernelArg::F32(q_scale),
                        KernelArg::U32(m),
                        KernelArg::U32(stride),
                    ],
                    [m, 1, 1],
                    16 * hk,
                )
                .map_err(|e| format!("hm_gdn_qk_norm_mt: {e}"))?;
            self.bar()?;
            // Split-column step5 (2 WGs per head, 256 threads each): same
            // per-column arithmetic (bitwise verified by gdn_step_check), twice
            // the work-groups -> 32 heads x 512 threads fits the B570 better.
            // HAOMANA_GDN_SPLIT=0 keeps the single-WG-per-head kernel.
            let gdn_split = !matches!(
                std::env::var("HAOMANA_GDN_SPLIT").as_deref(),
                Ok("0") | Ok("false")
            );
            if gdn_split {
                // nsplit=4 (4 WGs per head, 32 state columns each) exposes
                // 128 work-groups for 32 heads; `HAOMANA_GDN_SPLIT_N=4` opts in
                // (default 2).
                let nsplit: u32 = match std::env::var("HAOMANA_GDN_SPLIT_N").ok().as_deref() {
                    Some("4") => 4,
                    _ => 2,
                };
                self.be
                    .launch_wg(
                        "hm_gdn_step5_split_mt",
                        &[
                            KernelArg::Ptr(ws0.gy),
                            KernelArg::Ptr(gd.state),
                            KernelArg::Ptr(ws0.h),
                            KernelArg::Ptr(ws0.dec),
                            KernelArg::Ptr(ws0.beta),
                            KernelArg::U32(s_dim),
                            KernelArg::U32(hk),
                            KernelArg::U32(hv),
                            KernelArg::U32(m),
                            KernelArg::U32(stride),
                            KernelArg::U32(nsplit),
                        ],
                        [(hv * nsplit), 1, 1],
                        if nsplit == 4 { 128 } else { 256 },
                    )
                    .map_err(|e| format!("hm_gdn_step5_split_mt: {e}"))?;
            } else {
                self.be
                    .launch_wg(
                        "hm_gdn_step5_mt",
                        &[
                            KernelArg::Ptr(ws0.gy),
                            KernelArg::Ptr(gd.state),
                            KernelArg::Ptr(ws0.h),
                            KernelArg::Ptr(ws0.dec),
                            KernelArg::Ptr(ws0.beta),
                            KernelArg::U32(s_dim),
                            KernelArg::U32(hk),
                            KernelArg::U32(hv),
                            KernelArg::U32(m),
                            KernelArg::U32(stride),
                        ],
                        [hv, 1, 1],
                        512,
                    )
                    .map_err(|e| format!("hm_gdn_step5_mt: {e}"))?;
            }
            self.bar()?;
            self.be
                .launch_wg(
                    "hm_gdn_out_norm_mt",
                    &[
                        KernelArg::Ptr(ws0.gy),
                        KernelArg::Ptr(ws0.z),
                        KernelArg::Ptr(gd.ssm_norm),
                        KernelArg::F32(eps),
                        KernelArg::U32(s_dim),
                        KernelArg::U32(hv),
                        KernelArg::U32(m),
                        KernelArg::U32(stride),
                    ],
                    [m, (hv / 32).max(1), 1],
                    256,
                )
                .map_err(|e| format!("hm_gdn_out_norm_mt: {e}"))?;
        } else {
            self.be
                .launch_wg(
                    "hm_gdn_step3_mt",
                    &[
                        KernelArg::Ptr(ws0.gy),
                        KernelArg::Ptr(gd.state),
                        KernelArg::Ptr(ws0.h),
                        KernelArg::Ptr(ws0.dec),
                        KernelArg::Ptr(ws0.beta),
                        KernelArg::Ptr(ws0.z),
                        KernelArg::Ptr(gd.ssm_norm),
                        KernelArg::F32(eps),
                        KernelArg::U32(s_dim),
                        KernelArg::U32(hk),
                        KernelArg::U32(hv),
                        KernelArg::F32(q_scale),
                        KernelArg::U32(m),
                        KernelArg::U32(stride),
                    ],
                    [hv, 1, 1],
                    512,
                )
                .map_err(|e| format!("hm_gdn_step3_mt: {e}"))?;
        }
        self.bar()?;
        Ok(())
    }

    fn gdn_layer_dev(&self, layer: usize, ws: &Ws) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let lw = &self.layers[layer];
        let out_w = match lw.attn {
            AttnW::Gdn { out, .. } => out,
            _ => return Err(format!("gdn_layer_dev called on non-recurrent layer {layer}")),
        };
        let desc = self.batches[layer]
            .gdn
            .ok_or_else(|| format!("gdn L{layer}: missing batch desc"))?;
        // qkv + z + alpha + beta in one batch launch
        self.launch_batch(&desc, 0)?;
        self.fm();
        self.bar()?;
        self.fm();
        self.gdn_recur_dev(layer, ws)?;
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

    /// Grow the lazy QSA KV/raw caches to cover `need` tokens (doubling up to
    /// `qsa_max_ctx`), copying existing rows per layer and freeing the old
    /// buffers. Peak extra memory is one layer's new buffer.
    /// Lazily allocate the bf16 K/V copies for the long-context sparse
    /// attention kernel at the current KV capacity, releasing expert-cache pool
    /// slots for them (they are grown together with the f32 cache).
    fn ensure_qsa_kv16(&self) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let cap = self.qsa_kv_ctx.get();
        let qsa_layers = self.qsa_devs.borrow().iter().filter(|d| d.is_some()).count();
        if qsa_layers == 0 {
            return Ok(());
        }
        let any = self
            .qsa_devs
            .borrow()
            .iter()
            .any(|d| d.as_ref().map_or(false, |q| q.k16 != 0));
        if any {
            return Ok(());
        }
        let per_layer = cap * nkv * hd * 2;
        let total = per_layer.saturating_mul(2).saturating_mul(qsa_layers);
        self.release_cache_pool_bytes(total)?;
        let n_layers = self.qsa_devs.borrow().len();
        for layer in 0..n_layers {
            let qd = match self.qsa_devs.borrow().get(layer).and_then(|d| *d) {
                Some(q) => q,
                None => continue,
            };
            let k16 = self
                .be
                .alloc_device(per_layer.max(1))
                .map_err(|e| format!("alloc qsa k16 L{layer}: {e}"))?;
            let v16 = self
                .be
                .alloc_device(per_layer.max(1))
                .map_err(|e| format!("alloc qsa v16 L{layer}: {e}"))?;
            let mut nq = qd;
            nq.k16 = k16;
            nq.v16 = v16;
            if let Some(slot) = self.qsa_devs.borrow_mut().get_mut(layer) {
                *slot = Some(nq);
            }
        }
        eprintln!(
            "[gpu] QSA bf16 KV copies allocated: {} layers x {} tokens, {:.1} MiB (pool_end {} slots)",
            qsa_layers,
            cap,
            total as f64 / 1048576.0,
            self.cache_pool_end.get()
        );
        Ok(())
    }

    fn ensure_qsa_kv_capacity(&self, need: usize) -> Result<(), String> {
        let old_cap = self.qsa_kv_ctx.get();
        if need <= old_cap {
            return Ok(());
        }
        let max_ctx = self.qsa_max_ctx;
        if need > max_ctx {
            return Err(format!(
                "QSA: position {} exceeds device KV cache capacity {max_ctx}",
                need.saturating_sub(1)
            ));
        }
        let mut new_cap = old_cap.max(1);
        while new_cap < need {
            new_cap = (new_cap * 2).min(max_ctx);
            if new_cap >= need {
                break;
            }
        }
        let cfg = &self.model.cfg;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let idim = cfg.idx_dim;
        let n_layer = self.qsa_devs.borrow().len();
        // Release pool chunks sized to the extra KV/raw bytes first so the
        // total VRAM footprint stays within the budget after growth.
        let has16 = self
            .qsa_devs
            .borrow()
            .iter()
            .any(|d| d.as_ref().map_or(false, |q| q.k16 != 0));
        let per_tok = if self.kv_quant == 1 {
            nkv * hd * 2 + nkv * (hd / 64) * 2 * 2
        } else if self.kv_quant == 2 {
            nkv * hd + nkv * (hd / 64) * 2 * 2 + nkv * (hd / 32) * 18
        } else if self.kv_quant == 3 {
            nkv * (hd + (hd / 64) * 2 + (hd / 32) * 2)
        } else {
            nkv * hd * 2 * 4
        } + idim * 2
            + idim * 2 / cfg.idx_block.max(1)
            + if has16 { nkv * hd * 2 * 2 } else { 0 };
        let qsa_layers = self.qsa_devs.borrow().iter().filter(|d| d.is_some()).count();
        let growth_bytes = per_tok
            .saturating_mul(new_cap.saturating_sub(old_cap))
            .saturating_mul(qsa_layers);
        if std::env::var_os("HAOMANA_KV_DEBUG").is_some() {
            eprintln!(
                "[kv-debug] need={need} old={old_cap} new={new_cap} per_tok={per_tok} layers={qsa_layers} growth={growth_bytes} pool={}..{}",
                self.cache_pool_start, self.cache_pool_end.get()
            );
        }
        self.release_cache_pool_bytes(growth_bytes)?;
        let mut grown = 0usize;
        for layer in 0..n_layer {
            let qd = {
                let v = self.qsa_devs.borrow();
                match v.get(layer).and_then(|d| *d) {
                    Some(q) => q,
                    None => continue,
                }
            };
            let copy_grow = |old_ptr: u64, per_tok: usize, what: &str| -> Result<u64, String> {
                let old_bytes = old_cap.saturating_mul(per_tok);
                let new_bytes = new_cap.saturating_mul(per_tok);
                let np = self
                    .be
                    .alloc_device(new_bytes.max(1))
                    .map_err(|e| format!("grow qsa {what} L{layer}: {e}"))?;
                if old_bytes > 0 && old_ptr != 0 {
                    self.be
                        .copy_d2d_async(np, old_ptr, old_bytes)
                        .map_err(|e| format!("grow copy qsa {what} L{layer}: {e}"))?;
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    let _ = self.be.free(old_ptr);
                }
                Ok(np)
            };
            let mut nq = qd;
            if self.kv_quant == 0 {
                let slot_b = nkv * hd * 4;
                nq.k_cache = copy_grow(qd.k_cache, slot_b, "k_cache")?;
                nq.v_cache = copy_grow(qd.v_cache, slot_b, "v_cache")?;
                if qd.k16 != 0 {
                    let slot_b16 = nkv * hd * 2;
                    nq.k16 = copy_grow(qd.k16, slot_b16, "k16")?;
                    nq.v16 = copy_grow(qd.v16, slot_b16, "v16")?;
                }
            } else if self.kv_quant == 3 {
                let code_b = nkv * (hd / 2);
                nq.k_q = copy_grow(qd.k_q, code_b, "k_q")?;
                nq.k_s = copy_grow(qd.k_s, nkv * (hd / 64) * 2, "k_s")?;
                nq.v_q = copy_grow(qd.v_q, code_b, "v_q")?;
                nq.v_s = copy_grow(qd.v_s, nkv * (hd / 32) * 2, "v_s")?;
            } else {
                let ngrp = hd / 64;
                let code_b = nkv * hd;
                let scale_b = nkv * ngrp * 2;
                nq.k_q = copy_grow(qd.k_q, code_b, "k_q")?;
                nq.k_s = copy_grow(qd.k_s, scale_b, "k_s")?;
                let vq_b = if self.kv_quant == 1 { code_b } else { nkv * (hd / 32) * 18 };
                nq.v_q = copy_grow(qd.v_q, vq_b, "v_q")?;
                nq.v_s = copy_grow(qd.v_s, scale_b, "v_s")?;
            }
            nq.raw_cache = copy_grow(qd.raw_cache, idim * 2, "raw_cache")?;
            let rblk = cfg.idx_block.max(1);
            let old_blocks = old_cap / rblk + 2;
            let new_blocks = new_cap / rblk + 2;
            let np = self
                .be
                .alloc_device(new_blocks * idim * 2)
                .map_err(|e| format!("grow qsa pooled L{layer}: {e}"))?;
            if old_blocks > 0 && qd.pooled != 0 {
                self.be
                    .copy_d2d_async(np, qd.pooled, old_blocks * idim * 2)
                    .map_err(|e| format!("grow copy qsa pooled L{layer}: {e}"))?;
                self.be.sync_inner().map_err(|e| e.to_string())?;
                let _ = self.be.free(qd.pooled);
            }
            nq.pooled = np;
            if let Some(slot) = self.qsa_devs.borrow_mut().get_mut(layer) {
                *slot = Some(nq);
            }
            grown += 1;
        }
        self.qsa_kv_ctx.set(new_cap);
        eprintln!(
            "[gpu] QSA KV cache grown {old_cap} -> {new_cap} tokens ({grown} layers, pool_end {} slots)",
            self.cache_pool_end.get()
        );
        Ok(())
    }

    /// Shrink the lazy QSA KV/raw caches back toward the load-time baseline
    /// when a new session starts (position 0): the old rows are dead, so this
    /// reallocates smaller buffers without copying and hands the freed bytes
    /// back to the expert-cache pool. Without it the capacity only ever grew
    /// (2x steps) and one long prompt permanently took expert slots away from
    /// every later request in the same worker process.
    fn shrink_qsa_kv_capacity(&self, target: usize) -> Result<(), String> {
        let old_cap = self.qsa_kv_ctx.get();
        let target = target.max(self.qsa_kv_base);
        if self.host_kv || old_cap <= target || target == 0 {
            return Ok(());
        }
        let cfg = &self.model.cfg;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let idim = cfg.idx_dim;
        let rblk = cfg.idx_block.max(1);
        if nkv == 0 || hd == 0 {
            return Ok(());
        }
        let n_layer = self.qsa_devs.borrow().len();
        // No request is in flight (pos == 0 of a fresh session), but make sure
        // any copy/DMA left over from the previous request is complete before
        // freeing buffers.
        self.pump_wait()?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        let alloc = |bytes: usize, what: &str| -> Result<u64, String> {
            self.be
                .alloc_device(bytes.max(1))
                .map_err(|e| format!("shrink qsa {what}: {e}"))
        };
        let mut freed: usize = 0;
        for layer in 0..n_layer {
            let qd = match self.qsa_devs.borrow().get(layer).and_then(|d| *d) {
                Some(q) => q,
                None => continue,
            };
            let mut nq = qd;
            if self.kv_quant == 0 {
                let new_b = target * nkv * hd * 4;
                let old_b = old_cap * nkv * hd * 4;
                let nk = alloc(new_b, "k_cache")?;
                let nv = alloc(new_b, "v_cache")?;
                let _ = self.be.free(qd.k_cache);
                let _ = self.be.free(qd.v_cache);
                nq.k_cache = nk;
                nq.v_cache = nv;
                freed += old_b.saturating_sub(new_b) * 2;
                if qd.k16 != 0 {
                    let n16 = target * nkv * hd * 2;
                    let o16 = old_cap * nkv * hd * 2;
                    let nk16 = alloc(n16, "k16")?;
                    let nv16 = alloc(n16, "v16")?;
                    let _ = self.be.free(qd.k16);
                    let _ = self.be.free(qd.v16);
                    nq.k16 = nk16;
                    nq.v16 = nv16;
                    freed += o16.saturating_sub(n16) * 2;
                    // The bf16 copies are packed lazily up to `upto`; the new
                    // buffers start empty, so reset the watermark.
                    self.qsa_kv16_upto.borrow_mut()[layer] = 0;
                }
            } else if self.kv_quant == 3 {
                let code = nkv * (hd / 2);
                let ks = nkv * (hd / 64) * 2;
                let vs = nkv * (hd / 32) * 2;
                let nkq = alloc(target * code, "k_q")?;
                let nks = alloc(target * ks, "k_s")?;
                let nvq = alloc(target * code, "v_q")?;
                let nvs = alloc(target * vs, "v_s")?;
                let _ = self.be.free(qd.k_q);
                let _ = self.be.free(qd.k_s);
                let _ = self.be.free(qd.v_q);
                let _ = self.be.free(qd.v_s);
                nq.k_q = nkq;
                nq.k_s = nks;
                nq.v_q = nvq;
                nq.v_s = nvs;
                freed += (old_cap - target) * (code * 2 + ks + vs);
            } else {
                let ngrp = hd / 64;
                let code = nkv * hd;
                let scale = nkv * ngrp * 2;
                let vq_b = if self.kv_quant == 1 { code } else { nkv * (hd / 32) * 18 };
                let nkq = alloc(target * code, "k_q")?;
                let nks = alloc(target * scale, "k_s")?;
                let nvq = alloc(target * vq_b, "v_q")?;
                let nvs = alloc(target * scale, "v_s")?;
                let _ = self.be.free(qd.k_q);
                let _ = self.be.free(qd.k_s);
                let _ = self.be.free(qd.v_q);
                let _ = self.be.free(qd.v_s);
                nq.k_q = nkq;
                nq.k_s = nks;
                nq.v_q = nvq;
                nq.v_s = nvs;
                freed += (old_cap - target) * (code + vq_b + scale * 2);
            }
            let raw_new = target * idim * 2;
            let raw_old = old_cap * idim * 2;
            let raw = alloc(raw_new, "raw_cache")?;
            let _ = self.be.free(qd.raw_cache);
            nq.raw_cache = raw;
            freed += raw_old.saturating_sub(raw_new);
            let pooled_new = (target / rblk + 2) * idim * 2;
            let pooled_old = (old_cap / rblk + 2) * idim * 2;
            let pooled = alloc(pooled_new, "pooled")?;
            let _ = self.be.free(qd.pooled);
            nq.pooled = pooled;
            freed += pooled_old.saturating_sub(pooled_new);
            if let Some(slot) = self.qsa_devs.borrow_mut().get_mut(layer) {
                *slot = Some(nq);
            }
        }
        self.qsa_kv_ctx.set(target);
        // Hand the freed VRAM back to the expert cache pool (whole chunks).
        let mut added = 0usize;
        if self.slot_bytes > 0 {
            let slots = (freed / self.slot_bytes) / CACHE_POOL_CHUNK * CACHE_POOL_CHUNK;
            if slots > 0 {
                if let Ok(a) = self.grow_cache_pool_chunks(slots) {
                    added = a;
                }
            }
        }
        eprintln!(
            "[gpu] QSA KV cache shrunk {old_cap} -> {target} tokens (freed {:.1} MiB -> +{added} slots, pool_end {} slots)",
            freed as f64 / 1048576.0,
            self.cache_pool_end.get()
        );
        Ok(())
    }

    /// Full QSA attention/indexer layer on device: projections, per-head
    /// weighted RMSNorm + RoPE, KV/raw cache append, indexer block pooling and
    /// scoring, top-k selection (host only past the top-k cell width) and
    /// gated GQA attention. Everything is device-resident; within the indexer
    /// width there is no host synchronisation at all.
    fn qsa_layer_dev(&self, layer: usize, pos: usize) -> Result<(), String> {
        let cfg = &self.model.cfg;
        if cfg.n_head_kv == 0 || cfg.idx_dim == 0 {
            return Err(format!("qsa L{layer}: zero geometry"));
        }
        let desc = self.batches[layer]
            .qsa
            .ok_or_else(|| format!("qsa L{layer}: missing batch desc"))?;
        // y pointers are passed as kernel arguments so a lazy KV growth (which
        // replaces the cache buffers) needs no descriptor rebuild.
        let qd = self.qsa_devs.borrow()[layer]
            .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let idim = cfg.idx_dim;
        let slot_f = nkv * hd;
        let kdst = if self.kv_quant == 0 {
            qd.k_cache + (pos * slot_f) as u64 * 4
        } else {
            self.ws.qsa_kf
        };
        let vdst = if self.kv_quant == 0 {
            qd.v_cache + (pos * slot_f) as u64 * 4
        } else {
            self.ws.qsa_vf
        };
        let raw_dst = self.ws.qsa_ikf;
        let ys = [
            self.ws.qsa_qfull,
            kdst,
            vdst,
            self.ws.qsa_iq,
            raw_dst,
            0,
            0,
            0,
        ];
        self.qm(1600);
        let tys = desc.tys;
        let ns = desc.ns;
        self.launch_hm_batch_dyn(desc.desc_buf, &ys, 5, &tys[..5], &ns[..5], self.prefill_qsa_ok.get())?;
        self.bar()?;
        // Compress the raw indexer key (f32 scratch -> bf16 raw_cache slot).
        self.be
            .launch_wg(
                "hm_qsa_raw_bf16",
                &[
                    KernelArg::Ptr(qd.raw_cache + (pos * idim) as u64 * 2),
                    KernelArg::Ptr(self.ws.qsa_ikf),
                    KernelArg::U32(1),
                    KernelArg::U32(idim as u32),
                    KernelArg::U32(idim as u32),
                    KernelArg::U32(idim as u32),
                ],
                [1, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_qsa_raw_bf16: {e}"))?;
        self.bar()?;
        self.qm(1601);
        self.qsa_post_proj(layer, pos, &self.ws)
    }

    /// Per-token QSA norm+RoPE (+ optional KV quantisation) for the token whose
    /// projections are in `ws` and whose cache slot is at `pos`.
    fn qsa_norm_rope_dev(&self, layer: usize, pos: usize, ws: &Ws) -> Result<(), String> {
        let cfg = &self.model.cfg;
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
        let qd = self.qsa_devs.borrow()[layer]
            .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
        let kslot = if self.kv_quant == 0 {
            qd.k_cache + (pos * nkv * hd) as u64 * 4
        } else {
            ws.qsa_kf
        };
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
                    KernelArg::Ptr(self.rope_tab),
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
                    KernelArg::Ptr(ws.qsa_ikf),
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
        if self.kv_quant == 3 {
            self.be
                .launch_wg(
                    "hm_qsa_kv_quant_rk4",
                    &[
                        KernelArg::Ptr(ws.qsa_kf),
                        KernelArg::Ptr(ws.qsa_vf),
                        KernelArg::Ptr(qd.k_q),
                        KernelArg::Ptr(qd.k_s),
                        KernelArg::Ptr(qd.v_q),
                        KernelArg::Ptr(qd.v_s),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(pos as u32),
                    ],
                    [nkv as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_qsa_kv_quant_rk4: {e}"))?;
            self.be
                .launch_wg(
                    "hm_qsa_q_rot_rk4",
                    &[
                        KernelArg::Ptr(ws.qsa_qn),
                        KernelArg::Ptr(ws.qsa_qn),
                        KernelArg::U32(nh as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(hd as u32),
                    ],
                    [nh as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_qsa_q_rot_rk4: {e}"))?;
            self.bar()?;
        } else if self.kv_quant != 0 {
            self.be
                .launch_wg(
                    "hm_qsa_kv_quant",
                    &[
                        KernelArg::Ptr(ws.qsa_kf),
                        KernelArg::Ptr(ws.qsa_vf),
                        KernelArg::Ptr(qd.k_q),
                        KernelArg::Ptr(qd.k_s),
                        KernelArg::Ptr(qd.v_q),
                        KernelArg::Ptr(qd.v_s),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(pos as u32),
                        KernelArg::U32(self.kv_quant as u32),
                    ],
                    [nkv as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_qsa_kv_quant: {e}"))?;
            self.bar()?;
        }
        Ok(())
    }

    /// QSA norm+RoPE, indexer scoring/selection, attention and O projection for
    /// one token whose projections are already in `ws` (and cache slots at pos).
    fn qsa_post_proj(&self, layer: usize, pos: usize, ws: &Ws) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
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
        let (_, _, _, o_w, _, _) = match self.layers[layer].attn {
            AttnW::Qsa { q, k, v, o, iq, ik } => (q, k, v, o, iq, ik),
            _ => return Err(format!("qsa_layer_dev called on recurrent layer {layer}")),
        };
        self.qm(1607);
        self.qsa_norm_rope_dev(layer, pos, ws)?;
        self.qm(1602);
        let qd = self.qsa_devs.borrow()[layer]
            .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
        let n_bid = n_kv / rblock;

        let scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        let width_cap = cfg.idx_top_k + rblock - 1;
        let lstride = max_ctx as u32;
        let old_attn = std::env::var_os("HAOMANA_QSA_ATTN_OLD").is_some();
        if width_cap >= n_kv {
            // Every cell is attended: contiguous ids, no host round trip.
            if self.kv_quant == 3 {
                let dec_split = !old_attn
                    && !matches!(
                        std::env::var("HAOMANA_QSA_DEC_SPLIT").as_deref(),
                        Ok("0") | Ok("false")
                    );
                if dec_split && n_kv > 64 {
                    let ns_min = n_kv.div_ceil(288).max(1);
                    let nsplits = (n_kv.div_ceil(256)).clamp(ns_min, QSA_DEC_MAXSPLIT);
                    let pstride = hd + 4;
                    self.be
                        .launch_wg(
                            "hm_qsa_attn_dec_rk4",
                            &[
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_ids),
                                KernelArg::Ptr(ws.qsa_qn),
                                KernelArg::Ptr(qd.k_q),
                                KernelArg::Ptr(qd.k_s),
                                KernelArg::Ptr(qd.v_q),
                                KernelArg::Ptr(qd.v_s),
                                KernelArg::U32(pos as u32),
                                KernelArg::U32(nkv as u32),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(group as u32),
                                KernelArg::U32(n_kv as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::F32(scale),
                                KernelArg::U32(pstride as u32),
                                KernelArg::U32(0),
                            ],
                            [nh as u32, nsplits as u32, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec_rk4 (all): {e}"))?;
                    self.bar()?;
                    self.be
                        .launch_wg(
                            "hm_qsa_attn_dec_merge",
                            &[
                                KernelArg::Ptr(ws.qsa_attn),
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_qfull),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::U32(pstride as u32),
                            ],
                            [nh as u32, 1, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec_merge (all rk4): {e}"))?;
                } else {
                    let args = [
                        KernelArg::Ptr(ws.qsa_attn),
                        KernelArg::Ptr(ws.qsa_logits),
                        KernelArg::Ptr(ws.qsa_qn),
                        KernelArg::Ptr(ws.qsa_qfull),
                        KernelArg::Ptr(qd.k_q),
                        KernelArg::Ptr(qd.k_s),
                        KernelArg::Ptr(qd.v_q),
                        KernelArg::Ptr(qd.v_s),
                        KernelArg::Ptr(ws.qsa_ids),
                        KernelArg::U32(0),
                        KernelArg::U32(n_kv as u32),
                        KernelArg::U32(n_kv as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(lstride),
                        KernelArg::F32(scale),
                    ];
                    self.be
                        .launch_wg("hm_qsa_attn_v2_rk4", &args, [nh as u32, 1, 1], 256)
                        .map_err(|e| format!("hm_qsa_attn_v2_rk4 (all): {e}"))?;
                }
            } else if self.kv_quant != 0 {
                let args = [
                    KernelArg::Ptr(ws.qsa_attn),
                    KernelArg::Ptr(ws.qsa_logits),
                    KernelArg::Ptr(ws.qsa_qn),
                    KernelArg::Ptr(ws.qsa_qfull),
                    KernelArg::Ptr(qd.k_q),
                    KernelArg::Ptr(qd.k_s),
                    KernelArg::Ptr(qd.v_q),
                    KernelArg::Ptr(qd.v_s),
                    KernelArg::Ptr(ws.qsa_ids),
                    KernelArg::U32(0),
                    KernelArg::U32(n_kv as u32),
                    KernelArg::U32(n_kv as u32),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(group as u32),
                    KernelArg::U32(lstride),
                    KernelArg::F32(scale),
                    KernelArg::U32(self.kv_quant as u32),
                ];
                self.be
                    .launch_wg("hm_qsa_attn_v2_q8", &args, [nh as u32, 1, 1], 256)
                    .map_err(|e| format!("hm_qsa_attn_v2_q8 (all): {e}"))?;
            } else {
                let args = [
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
                ];
                // Split-cell decode attention over every cell when the cache is
                // small: one head per work-group serialises all cells behind
                // its barriers; splitting the cells over nsplits groups gives
                // many more work-groups to fill the GPU.
                let dec_split = !old_attn
                    && !matches!(
                        std::env::var("HAOMANA_QSA_DEC_SPLIT").as_deref(),
                        Ok("0") | Ok("false")
                    );
                let ns_min = n_kv.div_ceil(288).max(1);
                // The grouped kernel needs more splits: each work-group carries
                // 8 heads, so 8x fewer groups cover the same cells.
                let def_ns = if group == 8 && hd % 128 == 0 && self.qsa_dec_grp8() {
                    n_kv.div_ceil(24)
                } else {
                    n_kv.div_ceil(256)
                };
                let nsplits = std::env::var("HAOMANA_QSA_DEC_NS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(def_ns)
                    .clamp(ns_min, QSA_DEC_MAXSPLIT);
                if old_attn {
                    self.be
                        .launch("hm_qsa_attn", &args, [nh as u32, 1, 1])
                        .map_err(|e| format!("hm_qsa_attn (all): {e}"))?;
                } else if dec_split {
                    let pstride = hd + 4;
                    let grp8 = group == 8 && hd % 128 == 0 && self.qsa_dec_grp8();
                    let (dec_name, grid) = if grp8 {
                        ("hm_qsa_attn_dec_grp8", [nkv as u32, nsplits as u32, 1])
                    } else {
                        ("hm_qsa_attn_dec", [nh as u32, nsplits as u32, 1])
                    };
                    self.be
                        .launch_wg(
                            dec_name,
                            &[
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_ids),
                                KernelArg::Ptr(ws.qsa_qn),
                                KernelArg::Ptr(qd.k_cache),
                                KernelArg::Ptr(qd.v_cache),
                                KernelArg::U32(pos as u32),
                                KernelArg::U32(nkv as u32),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(group as u32),
                                KernelArg::U32(n_kv as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::F32(scale),
                                KernelArg::U32(pstride as u32),
                                KernelArg::U32(0),
                            ],
                            grid,
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec (all): {e}"))?;
                    self.bar()?;
                    self.be
                        .launch_wg(
                            "hm_qsa_attn_dec_merge",
                            &[
                                KernelArg::Ptr(ws.qsa_attn),
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_qfull),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::U32(pstride as u32),
                            ],
                            [nh as u32, 1, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec_merge (all): {e}"))?;
                } else {
                    self.be
                        .launch_wg("hm_qsa_attn_v2", &args, [nh as u32, 1, 1], 256)
                        .map_err(|e| format!("hm_qsa_attn_v2 (all): {e}"))?;
                }
            }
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
            let width = width_cap.min(n_kv);
            let mut ids: Vec<u32> = Vec::with_capacity(width);
            qsa_select_cells(bs, n_kv, rblock, width, &mut ids);
            self.be
                .copy_h2d_async(ws.qsa_ids, ids.as_ptr() as *const u8, width * 4)
                .map_err(|e| format!("upload qsa ids: {e}"))?;
            self.bar()?;
            if self.kv_quant == 3 {
                let dec_split = !old_attn
                    && !matches!(
                        std::env::var("HAOMANA_QSA_DEC_SPLIT").as_deref(),
                        Ok("0") | Ok("false")
                    );
                if dec_split && width > 64 {
                    let ns_min = width.div_ceil(288).max(1);
                    let nsplits = (width.div_ceil(256)).clamp(ns_min, QSA_DEC_MAXSPLIT);
                    let pstride = hd + 4;
                    self.be
                        .launch_wg(
                            "hm_qsa_attn_dec_rk4",
                            &[
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_ids),
                                KernelArg::Ptr(ws.qsa_qn),
                                KernelArg::Ptr(qd.k_q),
                                KernelArg::Ptr(qd.k_s),
                                KernelArg::Ptr(qd.v_q),
                                KernelArg::Ptr(qd.v_s),
                                KernelArg::U32(pos as u32),
                                KernelArg::U32(nkv as u32),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(group as u32),
                                KernelArg::U32(width as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::F32(scale),
                                KernelArg::U32(pstride as u32),
                                KernelArg::U32(1),
                            ],
                            [nh as u32, nsplits as u32, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec_rk4 (selected): {e}"))?;
                    self.bar()?;
                    self.be
                        .launch_wg(
                            "hm_qsa_attn_dec_merge",
                            &[
                                KernelArg::Ptr(ws.qsa_attn),
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_qfull),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::U32(pstride as u32),
                            ],
                            [nh as u32, 1, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec_merge (sel rk4): {e}"))?;
                } else {
                    let args = [
                        KernelArg::Ptr(ws.qsa_attn),
                        KernelArg::Ptr(ws.qsa_logits),
                        KernelArg::Ptr(ws.qsa_qn),
                        KernelArg::Ptr(ws.qsa_qfull),
                        KernelArg::Ptr(qd.k_q),
                        KernelArg::Ptr(qd.k_s),
                        KernelArg::Ptr(qd.v_q),
                        KernelArg::Ptr(qd.v_s),
                        KernelArg::Ptr(ws.qsa_ids),
                        KernelArg::U32(1),
                        KernelArg::U32(n_kv as u32),
                        KernelArg::U32(width as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(lstride),
                        KernelArg::F32(scale),
                    ];
                    self.be
                        .launch_wg("hm_qsa_attn_v2_rk4", &args, [nh as u32, 1, 1], 256)
                        .map_err(|e| format!("hm_qsa_attn_v2_rk4 (selected): {e}"))?;
                }
            } else if self.kv_quant != 0 {
                let args = [
                    KernelArg::Ptr(ws.qsa_attn),
                    KernelArg::Ptr(ws.qsa_logits),
                    KernelArg::Ptr(ws.qsa_qn),
                    KernelArg::Ptr(ws.qsa_qfull),
                    KernelArg::Ptr(qd.k_q),
                    KernelArg::Ptr(qd.k_s),
                    KernelArg::Ptr(qd.v_q),
                    KernelArg::Ptr(qd.v_s),
                    KernelArg::Ptr(ws.qsa_ids),
                    KernelArg::U32(1),
                    KernelArg::U32(n_kv as u32),
                    KernelArg::U32(width as u32),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(group as u32),
                    KernelArg::U32(lstride),
                    KernelArg::F32(scale),
                    KernelArg::U32(self.kv_quant as u32),
                ];
                self.be
                    .launch_wg("hm_qsa_attn_v2_q8", &args, [nh as u32, 1, 1], 256)
                    .map_err(|e| format!("hm_qsa_attn_v2_q8 (selected): {e}"))?;
            } else {
                let args = [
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
                ];
                // Split-cell decode attention: want ~256 cells per slice.
                let dec_split = !old_attn
                    && !matches!(
                        std::env::var("HAOMANA_QSA_DEC_SPLIT").as_deref(),
                        Ok("0") | Ok("false")
                    );
                // Each slice holds at most HM_QSA_DEC_MAXNS = 288 cells (local array).
                let ns_min = width.div_ceil(288).max(1);
                let def_ns = if group == 8 && hd % 128 == 0 && self.qsa_dec_grp8() {
                    width.div_ceil(32)
                } else {
                    width.div_ceil(256)
                };
                let nsplits = std::env::var("HAOMANA_QSA_DEC_NS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(def_ns)
                    .clamp(ns_min, QSA_DEC_MAXSPLIT);
                if old_attn {
                    self.be
                        .launch("hm_qsa_attn", &args, [nh as u32, 1, 1])
                        .map_err(|e| format!("hm_qsa_attn (selected): {e}"))?;
                } else if dec_split {
                    let pstride = hd + 4;
                    let grp8 = group == 8 && hd % 128 == 0 && self.qsa_dec_grp8();
                    let (dec_name, grid) = if grp8 {
                        ("hm_qsa_attn_dec_grp8", [nkv as u32, nsplits as u32, 1])
                    } else {
                        ("hm_qsa_attn_dec", [nh as u32, nsplits as u32, 1])
                    };
                    self.be
                        .launch_wg(
                            dec_name,
                            &[
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_ids),
                                KernelArg::Ptr(ws.qsa_qn),
                                KernelArg::Ptr(qd.k_cache),
                                KernelArg::Ptr(qd.v_cache),
                                KernelArg::U32(pos as u32),
                                KernelArg::U32(nkv as u32),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(group as u32),
                                KernelArg::U32(width as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::F32(scale),
                                KernelArg::U32(pstride as u32),
                                KernelArg::U32(1),
                            ],
                            grid,
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec: {e}"))?;
                    self.bar()?;
                    self.be
                        .launch_wg(
                            "hm_qsa_attn_dec_merge",
                            &[
                                KernelArg::Ptr(ws.qsa_attn),
                                KernelArg::Ptr(self.qsa_dec_part),
                                KernelArg::Ptr(ws.qsa_qfull),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::U32(pstride as u32),
                            ],
                            [nh as u32, 1, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec_merge: {e}"))?;
                } else {
                    self.be
                        .launch_wg("hm_qsa_attn_v2", &args, [nh as u32, 1, 1], 256)
                        .map_err(|e| format!("hm_qsa_attn_v2 (selected): {e}"))?;
                }
            }
        }
        self.bar()?;
        self.qm(1604);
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
        }?;
        self.qm(1605);
        if QSA_PROF.with(|c| c.get()) && pos % 16 == 5 {
            self.be.sync_inner().map_err(|e| e.to_string())?;
            let ts = unsafe { std::slice::from_raw_parts(self.pinned_seq as *const u64, 1608) };
            let d = |a: usize, b: usize| (ts[a] as f64 - ts[b] as f64) * 0.0515;
            eprintln!("[qsa-prof] L{layer} pos={pos} proj={:.1} norm={:.1} attn={:.1} out={:.1}",
                d(1601, 1600), d(1602, 1607), d(1604, 1602), d(1605, 1604));
        }
        Ok(())
    }

    // -------------------------------------------------------- device MoE layer

    /// Touch every 4 KiB page of the routed experts not held in the pinned host
    /// pool so their mmap page-table entries are established before decode.
    /// Populate the per-layer expert cache at load with the hottest experts
    /// from the trace order table (`hot_experts_40x256.bin`), so the first
    /// prompt does not pay cold CPU-miss latency for typical experts.
    fn preload_hot_cache(&self) -> Result<usize, String> {
        if !self.cache_lfu || self.cache_slots.get() == 0 {
            return Ok(0);
        }
        let hot: &[u8] = include_bytes!("../data/hot_experts_40x256.bin");
        if hot.len() < 8 || &hot[0..4] != b"HMHP" {
            return Ok(0);
        }
        let cfg = &self.model.cfg;
        let n_exp = cfg.n_expert;
        let total = cfg.n_layer * n_exp;
        let count = ((hot.len() - 8) / 2).min(total);
        let mut per_layer: Vec<Vec<usize>> = vec![Vec::new(); cfg.n_layer];
        for i in 0..count {
            let code = u16::from_le_bytes([hot[8 + 2 * i], hot[9 + 2 * i]]) as usize;
            let (l, e) = (code >> 8, code & 0xff);
            if l < cfg.n_layer && e < n_exp {
                per_layer[l].push(e);
            }
        }
        let mut plan: Vec<(usize, usize, usize)> = Vec::new();
        let mut used_per = vec![0usize; cfg.n_layer];
        for l in 0..cfg.n_layer {
            let start = self.cache_layer_start[l];
            let quota = self.cache_layer_quota[l];
            let mut k = 0usize;
            for &e in per_layer[l].iter() {
                if k >= quota || start + k >= self.cache_slots.get() {
                    break;
                }
                plan.push((start + k, l, e));
                k += 1;
            }
            used_per[l] = k;
        }
        // Fill the shared overflow pool with the next-hottest experts of each
        // layer so the entire cache is warm after load. Two layouts:
        //   slice (default): each layer's pool share is contiguous and aligned
        //     with `prompt_fill_layer_cache`'s per-layer pool slice, so the
        //     prompt fill sees those residents in place and only swaps the
        //     ones the prompt does not rank.
        //   round-robin (HAOMANA_PRELOAD_SLICE=0): legacy interleaved layout.
        let slice_mode = std::env::var("HAOMANA_PRELOAD_SLICE").ok().as_deref() != Some("0");
        if slice_mode {
            let n_layer = cfg.n_layer.max(1);
            let pool_total = self.cache_slots.get().saturating_sub(self.cache_pool_start);
            let share = pool_total / n_layer;
            for l in 0..n_layer {
                let base = self.cache_pool_start + l * share;
                let end = if l + 1 == n_layer { self.cache_slots.get() } else { base + share };
                for slot in base..end {
                    if let Some(&e) = per_layer[l].get(used_per[l]) {
                        used_per[l] += 1;
                        plan.push((slot, l, e));
                    }
                }
            }
        } else {
            let mut pool_slot = self.cache_pool_start;
            let mut progressed = true;
            while pool_slot < self.cache_slots.get() && progressed {
                progressed = false;
                for l in 0..cfg.n_layer {
                    if pool_slot >= self.cache_slots.get() {
                        break;
                    }
                    if let Some(&e) = per_layer[l].get(used_per[l]) {
                        used_per[l] += 1;
                        plan.push((pool_slot, l, e));
                        pool_slot += 1;
                        progressed = true;
                    }
                }
            }
        }
        if plan.is_empty() {
            return Ok(0);
        }
        // Reset any cache entries touched before the preload (warmup forward
        // streams through the cache bookkeeping).
        {
            self.cache_map.borrow_mut().clear();
            let mut sk = self.cache_slot_key.borrow_mut();
            for s in sk.iter_mut() {
                *s = None;
            }
            let mut inflight = self.cache_inflight.borrow_mut();
            for f in inflight.iter_mut() {
                *f = false;
            }
            let mut refs = self.cache_ref.borrow_mut();
            for f in refs.iter_mut() {
                *f = false;
            }
            let mut freq = self.cache_freq.borrow_mut();
            for f in freq.iter_mut() {
                *f = 0;
            }
        }
        let sb = self.slot_bytes;
        let batch = (64usize * 1024 * 1024 / sb.max(1)).max(1);
        let pinned = self
            .be
            .alloc_host_pinned(batch * sb)
            .map_err(|e| format!("preload hot expert pinned: {e}"))?;
        let base = pinned as usize;
        for chunk in plan.chunks(batch) {
            {
                use rayon::prelude::*;
                let mut tasks: Vec<(usize, &[u8])> = Vec::with_capacity(chunk.len() * 3);
                for (i, &(_slot, l, e)) in chunk.iter().enumerate() {
                    let info = &self.expert_info[l];
                    let (gs, us, ds) = self.expert_src_slices(l, e);
                    let dst = i * sb;
                    tasks.push((dst, gs));
                    tasks.push((dst + info.gate_bytes, us));
                    tasks.push((dst + info.gate_bytes + info.up_bytes, ds));
                }
                tasks.par_iter().for_each(|(off, src)| unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        (base as *mut u8).add(*off),
                        src.len(),
                    );
                });
            }
            for (i, &(slot, _l, _e)) in chunk.iter().enumerate() {
                self.be
                    .copy_h2d_async_copyq(
                        self.slot_addr(slot),
                        (base + i * sb) as *const u8,
                        sb,
                    )
                    .map_err(|e| format!("preload hot expert: {e}"))?;
            }
            self.be.copyq_sync().map_err(|e| e.to_string())?;
        }
        let _ = self.be.free(pinned);
        let mut map = self.cache_map.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut freq = self.cache_freq.borrow_mut();
        for &(slot, l, e) in plan.iter() {
            let key = ((l as u32) << 8) | e as u32;
            map.insert(key, slot);
            slot_key[slot] = Some(key);
            freq[l * n_exp + e] = 0;
        }
        Ok(plan.len())
    }

    fn prefault_expert_pages(&self) -> f64 {
        use rayon::prelude::*;
        let t = Instant::now();
        let n_layer = self.model.cfg.n_layer;
        let n_exp = self.model.cfg.n_expert;
        // Prefault budget: by default only the hottest experts from the hot
        // table (`HAOMANA_PREFAULT_MB`, default 2048 MiB ≈ 1264 experts) are
        // faulted in at load, so the process working set stays small instead of
        // pinning all ~16.25 GiB of mmap'd expert pages. `all` restores the
        // full touch; `0` skips prefault entirely.
        let budget_mb: Option<usize> = match std::env::var("HAOMANA_PREFAULT_MB").ok() {
            Some(v) if matches!(v.trim(), "all" | "full" | "-1") => None,
            Some(v) => match v.trim().parse::<usize>() {
                Ok(0) => return 0.0,
                Ok(mb) => Some(mb),
                Err(_) => Some(2048),
            },
            None => Some(2048),
        };
        let mut allow: Option<Vec<bool>> = None;
        if let Some(mb) = budget_mb {
            let sb = self.slot_bytes.max(1);
            let k = ((mb * 1024 * 1024) / sb).min(n_layer * n_exp);
            let mut a = vec![false; n_layer * n_exp];
            let hot: &[u8] = include_bytes!("../data/hot_experts_40x256.bin");
            if hot.len() >= 8 && &hot[0..4] == b"HMHP" {
                let cnt = ((hot.len() - 8) / 2).min(n_layer * n_exp);
                let mut taken = 0usize;
                for i in 0..cnt {
                    if taken >= k {
                        break;
                    }
                    let code = u16::from_le_bytes([hot[8 + 2 * i], hot[9 + 2 * i]]) as usize;
                    let (l, e) = (code >> 8, code & 0xff);
                    if l < n_layer && e < n_exp && !a[l * n_exp + e] {
                        a[l * n_exp + e] = true;
                        taken += 1;
                    }
                }
            }
            allow = Some(a);
        }
        let mut jobs: Vec<[(usize, usize); 3]> = Vec::new();
        for l in 0..n_layer {
            for e in 0..n_exp {
                if allow.as_ref().map_or(false, |a| !a[l * n_exp + e]) {
                    continue;
                }
                if !self.host_pool_reserved(l, e) {
                    let (g, u, d) = self.expert_src_slices(l, e);
                    jobs.push([
                        (g.as_ptr() as usize, g.len()),
                        (u.as_ptr() as usize, u.len()),
                        (d.as_ptr() as usize, d.len()),
                    ]);
                }
            }
        }
        let acc: u64 = jobs
            .par_iter()
            .map(|ranges| {
                let mut a = 0u64;
                for &(addr, len) in ranges {
                    let mut i = 0usize;
                    while i < len {
                        a = a.wrapping_add(unsafe { std::ptr::read_volatile((addr + i) as *const u8) } as u64);
                        i += 4096;
                    }
                }
                a
            })
            .sum();
        if acc == 0xdead_beef {
            eprintln!("touch {acc}");
        }
        t.elapsed().as_secs_f64()
    }

    /// Pool slot for (layer, expert) when the preloaded host complement holds it.
    #[inline]
    fn host_pool_slot(&self, layer: usize, e: usize) -> Option<usize> {
        if self.host_pool == 0 {
            return None;
        }
        let s = self.host_pool_slots[layer * self.model.cfg.n_expert + e].load(AtomicOrdering::Acquire);
        if s == u32::MAX || s == u32::MAX - 1 {
            None
        } else {
            Some(s as usize)
        }
    }

    /// Pinned host pool slot for (layer, expert): ready and in pinned RAM (not
    /// the anonymous mirror), so GPU kernels can read it over PCIe.
    #[inline]
    fn host_pool_pinned_slot(&self, layer: usize, e: usize) -> Option<usize> {
        let s = self.host_pool_slot(layer, e)?;
        if s < self.host_pool_pinned_slots {
            Some(s)
        } else {
            None
        }
    }

    /// True when (layer, expert) is reserved for the host pool (ready or still
    /// being copied by the background preload thread).
    #[inline]
    fn host_pool_reserved(&self, layer: usize, e: usize) -> bool {
        self.host_pool_slots[layer * self.model.cfg.n_expert + e].load(AtomicOrdering::Relaxed) != u32::MAX
    }

    /// Address of prefetched host-pool slot `s` (pinned or anonymous mirror).
    #[inline]
    fn pool_ptr(&self, s: usize) -> u64 {
        if s < self.host_pool_pinned_slots {
            if self.host_pool_chunk_slots > 0 {
                let ci = s / self.host_pool_chunk_slots;
                let off = (s % self.host_pool_chunk_slots) * self.slot_bytes;
                self.host_pool_chunks[ci] + off as u64
            } else {
                self.host_pool + (s * self.slot_bytes) as u64
            }
        } else {
            self.host_pool_anon + ((s - self.host_pool_pinned_slots) * self.slot_bytes) as u64
        }
    }

    /// True when every expert of `layer` is resident in the pinned mirror.
    fn mirror_layer_ready(&self, layer: usize) -> bool {
        if self.host_pool_chunk_slots == 0 {
            return false;
        }
        let ne = self.model.cfg.n_expert;
        let base = layer * ne;
        if base + ne > self.host_pool_slots.len() || base + ne > self.host_pool_pinned_slots {
            return false;
        }
        (0..ne).all(|e| {
            let s = self.host_pool_slots[base + e].load(AtomicOrdering::Acquire);
            s != u32::MAX && s != u32::MAX - 1
        })
    }

    /// Byte base pointers (gate, up, down) for a CPU expert evaluation: the
    /// host RAM complement when present, otherwise the mmap'd GGUF tensors.
    #[inline]
    fn expert_host_bases(&self, layer: usize, e: usize) -> (usize, usize, usize) {
        let info = &self.expert_info[layer];
        if let Some(s) = self.host_pool_slot(layer, e) {
            let base = self.pool_ptr(s) as usize;
            (base, base + info.gate_bytes, base + info.gate_bytes + info.up_bytes)
        } else {
            (
                info.gate_addr + e * info.ff * info.gate_rb,
                info.up_addr + e * info.ff * info.up_rb,
                info.down_addr + e * info.hidden * info.down_rb,
            )
        }
    }

    /// Source slices (gate, up, down) for copying an expert into the VRAM
    /// cache: the host RAM complement when present, otherwise the mmap tensors.
    #[inline]
    fn expert_src_slices<'a>(&'a self, layer: usize, e: usize) -> (&'a [u8], &'a [u8], &'a [u8]) {
        let info = &self.expert_info[layer];
        if let Some(s) = self.host_pool_slot(layer, e) {
            let base = self.pool_ptr(s) as usize;
            let gb = info.gate_bytes;
            let ub = info.up_bytes;
            let db = self.slot_bytes - gb - ub;
            unsafe {
                (
                    std::slice::from_raw_parts(base as *const u8, gb),
                    std::slice::from_raw_parts((base + gb) as *const u8, ub),
                    std::slice::from_raw_parts((base + gb + ub) as *const u8, db),
                )
            }
        } else {
            unsafe {
                (
                    row_slice(info.gate_addr, e * info.ff, info.gate_rb, info.ff),
                    row_slice(info.up_addr, e * info.ff, info.up_rb, info.ff),
                    row_slice(info.down_addr, e * info.hidden, info.down_rb, info.hidden),
                )
            }
        }
    }

    /// Move `slot` to the MRU end of the LRU list (also attaches a freshly
    /// allocated slot that is not in the list yet).
    fn lru_touch(&self, slot: usize) {
        let s = slot as u32;
        if self.cache_head.get() == s {
            return;
        }
        let mut prev = self.cache_prev.borrow_mut();
        let mut next = self.cache_next.borrow_mut();
        let p = prev[slot];
        let n = next[slot];
        if p != LRU_NIL || self.cache_tail.get() == s {
            if p != LRU_NIL {
                next[p as usize] = n;
            }
            if n != LRU_NIL {
                prev[n as usize] = p;
            } else {
                self.cache_tail.set(p);
            }
        }
        let h = self.cache_head.get();
        prev[slot] = LRU_NIL;
        next[slot] = h;
        if h != LRU_NIL {
            prev[h as usize] = s;
        }
        self.cache_head.set(s);
        if self.cache_tail.get() == LRU_NIL {
            self.cache_tail.set(s);
        }
    }

    /// Pick a cache slot for a new expert in LRU mode: a never-used free slot
    /// first, otherwise the least-recently-used slot that is neither used by
    /// the current layer (`used`) nor in-flight (`inflight`). The returned
    /// slot is detached from the LRU list; the caller calls `lru_touch` after
    /// assigning its new key.
    fn lru_take_slot(&self, used: &[usize], inflight: &[bool]) -> Option<usize> {
        let cached = self.cache_free.borrow_mut().pop();
        if let Some(s) = cached {
            return Some(s as usize);
        }
        let mut prev = self.cache_prev.borrow_mut();
        let mut next = self.cache_next.borrow_mut();
        let mut cur = self.cache_tail.get();
        while cur != LRU_NIL {
            let s = cur as usize;
            let p = prev[s];
            if !used.contains(&s) && !inflight.get(s).copied().unwrap_or(false) {
                if p != LRU_NIL {
                    next[p as usize] = LRU_NIL;
                } else {
                    self.cache_head.set(LRU_NIL);
                }
                prev[s] = LRU_NIL;
                next[s] = LRU_NIL;
                self.cache_tail.set(p);
                return Some(s);
            }
            cur = p;
        }
        None
    }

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
                if self.cache_lru {
                    self.lru_touch(slot);
                } else {
                    refs[slot] = true;
                }
                used.push(slot);
                bases[i] = self.slot_addr(slot);
                self.cache_hits.set(self.cache_hits.get() + 1);
                if self.perf.enabled {
                    self.perf.tok_hits.set(self.perf.tok_hits.get() + 1);
                }
            } else {
                self.cache_misses.set(self.cache_misses.get() + 1);
                if self.perf.enabled {
                    self.perf.tok_misses.set(self.perf.tok_misses.get() + 1);
                }
                let slot = if self.cache_lru {
                    let s = self
                        .lru_take_slot(&used, &[])
                        .ok_or_else(|| "expert cache: no free slot".to_string())?;
                    used.push(s);
                    if let Some(old) = slot_key[s].take() {
                        map.remove(&old);
                    }
                    map.insert(key, s);
                    slot_key[s] = Some(key);
                    self.lru_touch(s);
                    s
                } else {
                    let mut victim = None;
                    // Clock: first pass clears reference bits, second pass picks a victim.
                    // Pool chunks released by QSA KV growth are no longer addressable.
                    let live_slots = self.cache_pool_end.get();
                    if live_slots == 0 {
                        return Err(format!("expert cache: no live slots L{layer}"));
                    }
                    for _ in 0..live_slots * 2 {
                        let s = hand % live_slots;
                        hand = (s + 1) % live_slots;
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
                    slot
                };
                bases[i] = self.slot_addr(slot);
                misses.push((slot, e));
            }
        }
        if !self.cache_lru {
            self.cache_hand.set(hand);
        }
        drop(map);
        drop(slot_key);
        drop(refs);

        if !misses.is_empty() {
            // Earlier staging copies run on the copy-engine queue; make sure
            // they finished reading pinned_exp before it is overwritten.
            self.be.copyq_sync().map_err(|e| e.to_string())?;
            let base_addr = self.pinned_exp as usize;
            let mut copies: Vec<(usize, &[u8])> = Vec::with_capacity(3 * misses.len());
            for (mi, &(_, e)) in misses.iter().enumerate() {
                let dst = mi * sb;
                let (gs, us, ds) = self.expert_src_slices(layer, e);
                copies.push((dst, gs));
                copies.push((dst + info.gate_bytes, us));
                copies.push((dst + info.gate_bytes + info.up_bytes, ds));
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
                    .copy_h2d_async_copyq(
                        self.slot_addr(slot),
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


    /// Halve all LFU frequencies every `HAOMANA_CACHE_DECAY_EVERY` tokens
    /// (default 64) so the resident set tracks the current topic instead of
    /// accumulating stale early-session counts.
    fn maybe_decay_freq(&self, ntok: u64) {
        if !self.cache_lfu {
            return;
        }
        let every = std::env::var("HAOMANA_CACHE_DECAY_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(64);
        if every == 0 || ntok % every != 0 {
            return;
        }
        let mut freq = self.cache_freq.borrow_mut();
        for f in freq.iter_mut() {
            *f >>= 1;
        }
    }

    /// Global LFU rebalancing used by the adaptive exchange: every
    /// `swap_every` decode tokens, move up to `swap_budget` hot non-resident
    /// experts into the cache, evicting the lowest-score residents anywhere
    /// (across all layers and the shared pool). Free slots are used first.
    /// Admitted experts are queued on `pending_staging`; the caller flushes
    /// them right after, so the next token sees them as hits.
    fn adaptive_swap(&self, ntok: u64) -> usize {
        if !self.cache_lfu || self.swap_every == 0 || ntok % self.swap_every != 0 {
            return 0;
        }
        let n_exp = self.model.cfg.n_expert;
        let n_layer = self.model.cfg.n_layer;
        let end = self.cache_pool_end.get().min(self.cache_slots.get());
        if end == 0 || n_exp == 0 || n_exp > 256 {
            return 0;
        }
        let freq = self.cache_freq.borrow();
        let mut map = self.cache_map.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut inflight = self.cache_inflight.borrow_mut();
        // Candidates: non-resident experts with a score worth caching.
        let mut cands: Vec<(u32, u16, u16)> = Vec::new();
        for l in 0..n_layer {
            let base = l * n_exp;
            for e in 0..n_exp {
                let f = freq[base + e];
                if f < self.swap_min_freq {
                    continue;
                }
                let key = ((l as u32) << 8) | e as u32;
                if map.contains_key(&key) {
                    continue;
                }
                cands.push((f, l as u16, e as u16));
            }
        }
        if cands.is_empty() {
            return 0;
        }
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        // Free slots (no eviction needed) and evictable residents sorted by
        // ascending score.
        let mut free_slots: Vec<usize> = Vec::new();
        let mut victims: Vec<(u32, usize)> = Vec::new();
        for s in 0..end {
            if inflight[s] {
                continue;
            }
            match slot_key[s] {
                None => free_slots.push(s),
                Some(k) => {
                    let ol = (k >> 8) as usize;
                    let oe = (k & 0xff) as usize;
                    if ol < n_layer && oe < n_exp {
                        victims.push((freq[ol * n_exp + oe], s));
                    }
                }
            }
        }
        victims.sort_unstable_by_key(|&(f, s)| (f, s));
        let mut pending: Vec<(u32, u32, u32)> = Vec::new();
        let mut fi = 0usize;
        let mut vi = 0usize;
        for &(cf, l, e) in cands.iter() {
            if pending.len() >= self.swap_budget {
                break;
            }
            let slot = if fi < free_slots.len() {
                let s = free_slots[fi];
                fi += 1;
                Some(s)
            } else {
                while vi < victims.len()
                    && victims[vi].0.saturating_add(self.swap_margin) >= cf
                {
                    vi += 1;
                }
                if vi < victims.len() {
                    let s = victims[vi].1;
                    vi += 1;
                    Some(s)
                } else {
                    None
                }
            };
            let Some(slot) = slot else { break };
            let key = ((l as u32) << 8) | e as u32;
            if let Some(old) = slot_key[slot].take() {
                map.remove(&old);
            }
            map.insert(key, slot);
            slot_key[slot] = Some(key);
            inflight[slot] = true;
            pending.push((l as u32, e as u32, slot as u32));
        }
        let n = pending.len();
        if n > 0 {
            self.pending_staging.borrow_mut().extend(pending);
            if std::env::var_os("HAOMANA_SWAP_LOG").is_some() {
                eprintln!("[gpu] adaptive swap: {n} experts in (tok {ntok})");
            }
        }
        n
    }

    /// Device address of expert cache slot `slot`: base slots live in one
    /// contiguous allocation, pool slots in 16-slot chunks.
    #[inline]
    fn slot_addr(&self, slot: usize) -> u64 {
        let sb = self.slot_bytes;
        if slot < self.cache_pool_start {
            self.dev_cache + (slot * sb) as u64
        } else {
            let idx = slot - self.cache_pool_start;
            let chunks = self.dev_pool_chunks.borrow();
            chunks[idx / CACHE_POOL_CHUNK] + ((idx % CACHE_POOL_CHUNK) * sb) as u64
        }
    }

    /// Free tail pool chunks to make room for QSA KV growth, evicting the keys
    /// in those slots (the experts simply miss next time). Returns Ok when
    /// `bytes` worth of slots were released or when no pool is configured.
    fn release_cache_pool_bytes(&self, bytes: usize) -> Result<(), String> {
        if bytes == 0 || self.cache_pool_start >= self.cache_slots.get() {
            return Ok(());
        }
        // Drain outstanding pump/copy-queue DMA before freeing pool chunks, so
        // neither the worker nor pump_entries targets released VRAM.
        self.pump_wait()?;
        let sb = self.slot_bytes;
        let mut need_slots = bytes.div_ceil(sb);
        let start = self.cache_pool_start;
        let mut chunks = self.dev_pool_chunks.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut map = self.cache_map.borrow_mut();
        let old_end = self.cache_pool_end.get();
        while need_slots > 0 && !chunks.is_empty() {
            let n = chunks.len();
            let chunk_start = start + (n - 1) * CACHE_POOL_CHUNK;
            let chunk_end = self.cache_pool_end.get();
            for slot in chunk_start..chunk_end {
                if let Some(key) = slot_key[slot].take() {
                    map.remove(&key);
                }
            }
            let p = chunks.pop().unwrap();
            let _ = self.be.free(p);
            self.cache_pool_end.set(chunk_start);
            need_slots = need_slots.saturating_sub(chunk_end - chunk_start);
        }
        let new_end = self.cache_pool_end.get();
        if new_end < old_end {
            self.pool_shrink_gen.set(self.pool_shrink_gen.get() + 1);
        }
        // Invariant: cache_slots == cache_pool_end (live total slots). Several
        // call sites (stream_select_bank, moe_layer_stream_mt) use cache_slots as
        // the live pool boundary; leaving it at the old capacity let them pick
        // slots >= pool_end whose chunks were freed (panic in slot_addr / DMA
        // into freed VRAM).
        self.cache_slots.set(new_end);
        map.retain(|_, &mut s| s < new_end);
        self.pending_staging
            .borrow_mut()
            .retain(|&(_, _, slot)| (slot as usize) < new_end);
        self.pump_entries
            .borrow_mut()
            .retain(|&(slot, _)| (slot as usize) < new_end);
        for s in new_end..slot_key.len() {
            slot_key[s] = None;
        }
        let mut inflight = self.cache_inflight.borrow_mut();
        for v in inflight.iter_mut().skip(new_end) {
            *v = false;
        }
        let _ = old_end;
        if need_slots > 0 {
            return Err(format!(
                "QSA KV growth needs {bytes} bytes but the expert cache pool is exhausted"
            ));
        }
        Ok(())
    }

    /// Bump the non-decaying usage frequency of the routed experts (LFU policy).
    #[inline]
    fn bump_freq(&self, layer: usize, sel: &[usize]) {
        if !self.cache_lfu {
            return;
        }
        let n_exp = self.model.cfg.n_expert;
        let mut freq = self.cache_freq.borrow_mut();
        let base = layer * n_exp;
        for &e in sel {
            let f = &mut freq[base + e];
            *f = f.saturating_add(1);
        }
    }

    /// Per-layer LFU resolve: hits come from the layer's fixed slot range; a
    /// miss is admitted only into a free slot or by evicting the layer's
    /// least-frequently-used resident when its own frequency exceeds the
    /// victim's by `cache_margin`. Once warm this stops cache churn entirely,
    /// removing the per-token staging copy/DMA that dominated the clock policy.
    fn resolve_experts_lfu(
        &self,
        layer: usize,
        sel: &[usize],
        weights: &[f32],
        admit_cell: &Cell<usize>,
    ) -> (Vec<u64>, Vec<f32>, Vec<(usize, f32)>) {
        let sb = self.slot_bytes;
        let n_exp = self.model.cfg.n_expert;
        let start = self.cache_layer_start[layer];
        let quota = self.cache_layer_quota[layer];
        let mut map = self.cache_map.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut inflight = self.cache_inflight.borrow_mut();
        let freq = self.cache_freq.borrow();
        let mut used: Vec<usize> = Vec::with_capacity(sel.len());
        // Protect every resident slot selected by this token (in selection order
        // they are not all visited yet) from being evicted as a victim.
        for &e in sel.iter() {
            let key = ((layer as u32) << 8) | e as u32;
            if let Some(&slot) = map.get(&key) {
                if !used.contains(&slot) {
                    used.push(slot);
                }
            }
        }
        let mut hit_bases: Vec<u64> = Vec::with_capacity(sel.len());
        let mut hit_weights: Vec<f32> = Vec::with_capacity(sel.len());
        let mut misses: Vec<(usize, f32)> = Vec::new();
        let mut admit_left = if std::env::var_os("HAOMANA_CACHE_FREEZE").is_some() {
            0
        } else {
            admit_cell.get()
        };
        let mut pending = Vec::new();
        for (i, &e) in sel.iter().enumerate() {
            let key = ((layer as u32) << 8) | e as u32;
            let hit_slot = map.get(&key).copied().filter(|&s| !inflight[s]);
            if let Some(slot) = hit_slot {
                hit_bases.push(self.slot_addr(slot));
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
                if admit_left == 0 {
                    continue;
                }
                // The expert may already have an in-flight copy (admitted by an
                // earlier token of the same window): record the CPU miss but do
                // not allocate a second slot for the same key.
                if map.contains_key(&key) {
                    continue;
                }
                let f_in = freq[layer * n_exp + e];
                let mut free_slot: Option<usize> = None;
                let mut victim: Option<(u32, usize)> = None;
                for s in start..start + quota {
                    if used.contains(&s) || inflight[s] {
                        continue;
                    }
                    match slot_key[s] {
                        None => {
                            free_slot = Some(s);
                            break;
                        }
                        Some(old) => {
                            let ol = (old >> 8) as usize;
                            let oe = (old & 0xff) as usize;
                            if ol >= self.cache_layer_start.len() || oe >= n_exp {
                                continue;
                            }
                            let of = freq[ol * n_exp + oe];
                            if victim.map_or(true, |(vf, _)| of < vf) {
                                victim = Some((of, s));
                            }
                        }
                    }
                }
                let mut slot = if let Some(s) = free_slot {
                    Some(s)
                } else if let Some((vf, s)) = victim {
                    if f_in > vf.saturating_add(self.cache_margin) {
                        Some(s)
                    } else {
                        None
                    }
                } else {
                    None
                };
                // Shared overflow pool: a layer beyond its base quota may claim
                // a free pool slot or evict the pool's least-frequent resident.
                if slot.is_none() && self.cache_pool_start < self.cache_pool_end.get() {
                    let mut p_free: Option<usize> = None;
                    let mut p_victim: Option<(u32, usize)> = None;
                    for s in self.cache_pool_start..self.cache_pool_end.get() {
                        if used.contains(&s) || inflight[s] {
                            continue;
                        }
                        match slot_key[s] {
                            None => {
                                p_free = Some(s);
                                break;
                            }
                            Some(old) => {
                                let ol = (old >> 8) as usize;
                                let oe = (old & 0xff) as usize;
                                if ol >= self.cache_layer_start.len() || oe >= n_exp {
                                    continue;
                                }
                                let of = freq[ol * n_exp + oe];
                                if p_victim.map_or(true, |(vf, _)| of < vf) {
                                    p_victim = Some((of, s));
                                }
                            }
                        }
                    }
                    slot = if let Some(s) = p_free {
                        Some(s)
                    } else if let Some((vf, s)) = p_victim {
                        if f_in > vf.saturating_add(self.cache_margin) {
                            Some(s)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                }
                if let Some(slot) = slot {
                    if let Some(old) = slot_key[slot].take() {
                        map.remove(&old);
                    }
                    map.insert(key, slot);
                    slot_key[slot] = Some(key);
                    inflight[slot] = true;
                    used.push(slot);
                    admit_left -= 1;
                    pending.push((layer as u32, e as u32, slot as u32));
                }
            }
        }
        drop(freq);
        drop(inflight);
        drop(map);
        drop(slot_key);
        admit_cell.set(admit_left);
        if !pending.is_empty() {
            self.pending_staging.borrow_mut().extend(pending);
        }
        (hit_bases, hit_weights, misses)
    }

    /// Admit the selected experts of one verified (but not yet admitted) row
    /// using the same per-layer LFU rules as `resolve_experts_lfu` (free slot
    /// first, otherwise evict the layer's least-frequent resident only when the
    /// incoming expert's frequency exceeds it by `cache_margin`). Used by
    /// `commit_verify_routes` after the speculative verify acceptance decision.
    fn lfu_admit_post(&self, layer: usize, sel: &[usize], admit_left: &mut usize) {
        if *admit_left == 0 {
            return;
        }
        let n_exp = self.model.cfg.n_expert;
        let start = self.cache_layer_start[layer];
        let quota = self.cache_layer_quota[layer];
        let mut map = self.cache_map.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut inflight = self.cache_inflight.borrow_mut();
        let freq = self.cache_freq.borrow();
        let mut used: Vec<usize> = Vec::with_capacity(sel.len());
        for &e in sel.iter() {
            let key = ((layer as u32) << 8) | e as u32;
            if let Some(&slot) = map.get(&key) {
                if !used.contains(&slot) {
                    used.push(slot);
                }
            }
        }
        let mut pending = Vec::new();
        for &e in sel.iter() {
            if *admit_left == 0 {
                break;
            }
            let key = ((layer as u32) << 8) | e as u32;
            if map.contains_key(&key) {
                continue;
            }
            let f_in = freq[layer * n_exp + e];
            let mut free_slot: Option<usize> = None;
            let mut victim: Option<(u32, usize)> = None;
            for s in start..start + quota {
                if used.contains(&s) || inflight[s] {
                    continue;
                }
                match slot_key[s] {
                    None => {
                        free_slot = Some(s);
                        break;
                    }
                    Some(old) => {
                        let ol = (old >> 8) as usize;
                        let oe = (old & 0xff) as usize;
                        if ol >= self.cache_layer_start.len() || oe >= n_exp {
                            continue;
                        }
                        let of = freq[ol * n_exp + oe];
                        if victim.map_or(true, |(vf, _)| of < vf) {
                            victim = Some((of, s));
                        }
                    }
                }
            }
            let mut slot = if let Some(s) = free_slot {
                Some(s)
            } else if let Some((vf, s)) = victim {
                if f_in > vf.saturating_add(self.cache_margin) {
                    Some(s)
                } else {
                    None
                }
            } else {
                None
            };
            if slot.is_none() && self.cache_pool_start < self.cache_pool_end.get() {
                let mut p_free: Option<usize> = None;
                let mut p_victim: Option<(u32, usize)> = None;
                for s in self.cache_pool_start..self.cache_pool_end.get() {
                    if used.contains(&s) || inflight[s] {
                        continue;
                    }
                    match slot_key[s] {
                        None => {
                            p_free = Some(s);
                            break;
                        }
                        Some(old) => {
                            let ol = (old >> 8) as usize;
                            let oe = (old & 0xff) as usize;
                            if ol >= self.cache_layer_start.len() || oe >= n_exp {
                                continue;
                            }
                            let of = freq[ol * n_exp + oe];
                            if p_victim.map_or(true, |(vf, _)| of < vf) {
                                p_victim = Some((of, s));
                            }
                        }
                    }
                }
                slot = if let Some(s) = p_free {
                    Some(s)
                } else if let Some((vf, s)) = p_victim {
                    if f_in > vf.saturating_add(self.cache_margin) {
                        Some(s)
                    } else {
                        None
                    }
                } else {
                    None
                };
            }
            if let Some(slot) = slot {
                if let Some(old) = slot_key[slot].take() {
                    map.remove(&old);
                }
                map.insert(key, slot);
                slot_key[slot] = Some(key);
                inflight[slot] = true;
                used.push(slot);
                *admit_left -= 1;
                pending.push((layer as u32, e as u32, slot as u32));
            }
        }
        drop(freq);
        drop(inflight);
        drop(map);
        drop(slot_key);
        if !pending.is_empty() {
            self.pending_staging.borrow_mut().extend(pending);
        }
    }

    /// Commit the routed experts of `accepted_drafts` draft rows (verify rows
    /// `1..=accepted_drafts`) recorded during the last `verify_chunk`: bump
    /// their LFU frequency and admit misses under the normal per-row budget.
    /// Rows that were rejected are never committed, so draft-only experts stop
    /// polluting the cache while accepted draft tokens now warm it like normal
    /// decode tokens. The admitted experts are staged and awaited so the next
    /// verify round can already use them as hits.
    pub(super) fn commit_verify_routes(&self, accepted_drafts: usize) -> Result<(), String> {
        if !self.cache_lfu || !self.cpu_expert || self.quiet.get() || accepted_drafts == 0 {
            return Ok(());
        }

        let m = self.verify_m.get();
        let topk = self.verify_topk.get();
        let a = accepted_drafts.min(m.saturating_sub(1));
        if a == 0 || topk == 0 {
            return Ok(());
        }
        let n_layer = self.model.cfg.n_layer;
        let routes = self.verify_routes.borrow();
        if routes.len() < n_layer * m * topk {
            return Ok(());
        }
        let mut budgets: Vec<usize> = vec![self.admit_max; a];
        let mut sel: Vec<usize> = Vec::with_capacity(topk);
        for b in 1..=a {
            for layer in 0..n_layer {
                let off = (layer * m + b) * topk;
                sel.clear();
                sel.extend(routes[off..off + topk].iter().map(|&e| e as usize));
                self.bump_freq(layer, &sel);
                self.lfu_admit_post(layer, &sel, &mut budgets[b - 1]);
            }
        }
        drop(routes);
        // Leave the admitted experts queued in `pending_staging`: the next
        // verify window's per-layer staging pump (and its final flush) copy
        // them to pinned memory while the GPU runs the dense kernels instead
        // of blocking this round with a synchronous host copy of up to
        // `admit_max` experts per accepted row (~20-35 ms/round measured).
        Ok(())
    }

    /// P2 resolve: experts already in the VRAM cache are returned as GPU hits
    /// (bases + weights); the rest are computed on the CPU this token. A miss
    /// is admitted into a cache slot only when its per-layer heat is at least
    /// `admit_threshold`, the per-token admission budget is not exhausted and a
    /// victim slot exists; admitted experts are staged at token end.
    fn resolve_experts_cpu(&self, layer: usize, sel: &[usize], weights: &[f32], admit_cell: &Cell<usize>) -> (Vec<u64>, Vec<f32>, Vec<(usize, f32)>) {
        if self.cache_lfu {
            return self.resolve_experts_lfu(layer, sel, weights, admit_cell);
        }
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
        let mut admit_left = admit_cell.get();
        let mut pending = Vec::new();
        for (i, &e) in sel.iter().enumerate() {
            let key = ((layer as u32) << 8) | e as u32;
            // A slot only counts as a hit once its staging copy has completed
            // (in-flight slots are protected from eviction until token end).
            let hit_slot = map.get(&key).copied().filter(|&s| !inflight[s]);
            if let Some(slot) = hit_slot {
                if self.cache_lru {
                    self.lru_touch(slot);
                } else {
                    refs[slot] = true;
                }
                used.push(slot);
                hit_bases.push(self.slot_addr(slot));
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
                let allow = if self.cache_lru {
                    true
                } else {
                    heat[layer][e] >= self.admit_threshold
                };
                if admit_left > 0 && allow && !map.contains_key(&key) {
                    let victim = if self.cache_lru {
                        self.lru_take_slot(&used, &inflight)
                    } else {
                        let mut victim = None;
                        let live_slots = self.cache_pool_end.get();
                        for _ in 0..live_slots * 2 {
                            let s = hand % live_slots.max(1);
                            hand = (s + 1) % live_slots.max(1);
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
                        victim
                    };
                    if let Some(slot) = victim {
                        if let Some(old) = slot_key[slot].take() {
                            map.remove(&old);
                        }
                        map.insert(key, slot);
                        slot_key[slot] = Some(key);
                        if self.cache_lru {
                            self.lru_touch(slot);
                        } else {
                            refs[slot] = true;
                        }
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
        if !self.cache_lru {
            self.cache_hand.set(hand);
        }
        admit_cell.set(admit_left);
        if !pending.is_empty() {
            self.pending_staging.borrow_mut().extend(pending);
        }
        (hit_bases, hit_weights, misses)
    }

    /// Move up to `self.gpu_miss_slots` unique miss experts of `layer` from the
    /// CPU path to scratch VRAM slots: stage their weights through the pinned
    /// mirror and append their device bases/weights to each token's hit list so
    /// the existing GPU routed/grouped kernels compute them together with the
    /// resident hits (sharing weight reads across tokens). Returns the number of
    /// experts offloaded; remaining entries stay in `misses` for the CPU path.
    fn offload_gpu_misses(
        &self,
        layer: usize,
        misses: &mut [Vec<(usize, f32)>],
        hit_bases: &mut [Vec<u64>],
        hit_weights: &mut [Vec<f32>],
    ) -> Result<usize, String> {
        let cap = self.gpu_miss_slots;
        if cap == 0 || misses.iter().all(|ms| ms.is_empty()) {
            return Ok(0);
        }
        let sb = self.slot_bytes;
        let mut omap: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        let mut entries: Vec<(usize, usize)> = Vec::new();
        for b in 0..misses.len() {
            let mut keep = Vec::with_capacity(misses[b].len());
            for &(e, w) in misses[b].iter() {
                let slot = if let Some(&s) = omap.get(&e) {
                    Some(s)
                } else if omap.len() < cap {
                    let s = omap.len();
                    omap.insert(e, s);
                    entries.push((e, s));
                    Some(s)
                } else {
                    None
                };
                if let Some(s) = slot {
                    hit_bases[b].push(self.dev_tmp + (s * sb) as u64);
                    hit_weights[b].push(w);
                } else {
                    keep.push((e, w));
                }
            }
            misses[b] = keep;
        }
        if entries.is_empty() {
            return Ok(0);
        }
        let n_off = entries.len();
        let info = &self.expert_info[layer];
        let base_addr = self.pinned_tmp as usize;
        let stats = self.perf.enabled;
        let t_stage = if stats { Some(Instant::now()) } else { None };
        {
            use rayon::prelude::*;
            let mut tasks: Vec<(usize, &[u8])> = Vec::with_capacity(n_off * 3);
            for &(e, slot) in entries.iter() {
                let dst = slot * sb;
                let (gs, us, ds) = self.expert_src_slices(layer, e);
                tasks.push((dst, gs));
                tasks.push((dst + info.gate_bytes, us));
                tasks.push((dst + info.gate_bytes + info.up_bytes, ds));
            }
            tasks.par_iter().for_each(|(off, src)| unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr as *mut u8).add(*off), src.len());
            });
        }
        if let Some(t) = t_stage {
            self.perf.tok_stage_ns.set(self.perf.tok_stage_ns.get() + t.elapsed().as_nanos() as u64);
            self.perf
                .tok_miss_bytes
                .set(self.perf.tok_miss_bytes.get() + (n_off * sb) as u64);
        }
        let t_h2d = if stats { Some(Instant::now()) } else { None };
        for &(_e, slot) in entries.iter() {
            self.be
                .copy_h2d_async(
                    self.dev_tmp + (slot * sb) as u64,
                    (base_addr + slot * sb) as *const u8,
                    sb,
                )
                .map_err(|e| format!("offload miss expert L{layer}: {e}"))?;
        }
        if let Some(t) = t_h2d {
            self.perf.tok_h2d_ns.set(self.perf.tok_h2d_ns.get() + t.elapsed().as_nanos() as u64);
        }
        Ok(n_off)
    }

    /// Issue the mmap -> VRAM staging copies for experts admitted into the
    /// cache since the last flush. Called right after routing resolves misses
    /// so the DMA runs concurrently with the rest of the token's compute.
    fn flush_staging(&self) -> Result<(), String> {
        let pending = std::mem::take(&mut *self.pending_staging.borrow_mut());
        if pending.is_empty() {
            return Ok(());
        }
        // The pump worker may still have copy-queue batches in flight; drain
        // it before this path appends its own copies to the same queue.
        self.pump_wait()?;
        let sb = self.slot_bytes;
        let stats = self.perf.enabled;
        // Pinned staging is the default: it overlaps the mmap->pinned copy with
        // the GPU and avoids blocking on pageable copies inside the H2D call
        // (measured faster for batched prefill / merged verify MoE). The old
        // direct mmap->VRAM path stays available via HAOMANA_STAGE_DIRECT=1.
        let direct = matches!(
            std::env::var("HAOMANA_STAGE_DIRECT").as_deref(),
            Ok("1") | Ok("true")
        );
        if direct {
            let t_h2d = if stats { Some(Instant::now()) } else { None };
            for &(layer, e, slot) in pending.iter() {
                let info = &self.expert_info[layer as usize];
                let e = e as usize;
                let dst = self.slot_addr(slot as usize);
                let (gs, us, ds) = self.expert_src_slices(layer as usize, e);
                self.be
                    .copy_h2d_async_copyq(dst, gs.as_ptr(), gs.len())
                    .map_err(|e| format!("stage expert gate: {e}"))?;
                self.be
                    .copy_h2d_async_copyq(dst + info.gate_bytes as u64, us.as_ptr(), us.len())
                    .map_err(|e| format!("stage expert up: {e}"))?;
                self.be
                    .copy_h2d_async_copyq(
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
            // Experts already in the pinned host pool go straight to VRAM via
            // one DMA copy (no CPU staging copy); the rest use the pinned ring.
            let mut staged: Vec<(u32, u32, u32)> = Vec::with_capacity(pending.len());
            let t_h2d0 = if stats { Some(Instant::now()) } else { None };
            for &(layer, e, slot) in pending.iter() {
                if let Some(ps) = self.host_pool_slot(layer as usize, e as usize) {
                    if ps >= self.host_pool_pinned_slots {
                        // Anonymous host mirror: stage through the pinned ring
                        // with a fast RAM copy, then DMA.
                        staged.push((layer, e, slot));
                        continue;
                    }
                    let src = self.pool_ptr(ps);
                    self.be
                        .copy_h2d_async_copyq(
                            self.slot_addr(slot as usize),
                            src as *const u8,
                            sb,
                        )
                        .map_err(|e| format!("stage pool expert: {e}"))?;
                    if stats {
                        self.perf.tok_miss_bytes.set(self.perf.tok_miss_bytes.get() + sb as u64);
                    }
                } else {
                    staged.push((layer, e, slot));
                }
            }
            if let Some(t) = t_h2d0 {
                self.perf.tok_h2d_ns.set(self.perf.tok_h2d_ns.get() + t.elapsed().as_nanos() as u64);
            }
            let base_addr = self.pinned_exp as usize;
            let cap = (self._pinned_exp_bytes / sb).max(1);
            if !staged.is_empty() {
                // Previous flush's H2D copies may still be reading pinned_exp.
                self.be.copyq_sync().map_err(|e| e.to_string())?;
            }
            let mut off0 = 0usize;
            while off0 < staged.len() {
                let end = (off0 + cap).min(staged.len());
                let chunk = &staged[off0..end];
                let t_stage = if stats { Some(Instant::now()) } else { None };
                {
                    use rayon::prelude::*;
                    let mut tasks: Vec<(usize, &[u8])> = Vec::with_capacity(chunk.len() * 3);
                    for (pi, &(layer, e, _slot)) in chunk.iter().enumerate() {
                        let info = &self.expert_info[layer as usize];
                        let e = e as usize;
                        let dst = pi * sb;
                        let (gs, us, ds) = self.expert_src_slices(layer as usize, e);
                        tasks.push((dst, gs));
                        tasks.push((dst + info.gate_bytes, us));
                        tasks.push((dst + info.gate_bytes + info.up_bytes, ds));
                    }
                    tasks.par_iter().for_each(|(off, src)| unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr as *mut u8).add(*off), src.len());
                    });
                }
                if let Some(t) = t_stage {
                    self.perf.tok_stage_ns.set(self.perf.tok_stage_ns.get() + t.elapsed().as_nanos() as u64);
                    self.perf.tok_miss_bytes.set(self.perf.tok_miss_bytes.get() + (chunk.len() * sb) as u64);
                }
                let t_h2d = if stats { Some(Instant::now()) } else { None };
                for (pi, &(_layer, _e, slot)) in chunk.iter().enumerate() {
                    self.be
                        .copy_h2d_async_copyq(
                            self.slot_addr(slot as usize),
                            (base_addr + pi * sb) as *const u8,
                            sb,
                        )
                        .map_err(|e| format!("stage admitted expert: {e}"))?;
                }
                if let Some(t) = t_h2d {
                    self.perf.tok_h2d_ns.set(self.perf.tok_h2d_ns.get() + t.elapsed().as_nanos() as u64);
                }
                if end < staged.len() {
                    // The pinned buffer is reused for the next chunk: wait for
                    // the H2D copies to finish reading it first.
                    self.be.copyq_sync().map_err(|e| e.to_string())?;
                }
                off0 = end;
            }
        }
        Ok(())
    }

    /// Staging pump (phase 1): move up to `max_n` pending admitted experts from
    /// the mmap into the current parity half of the pinned pump buffer. Called
    /// while the GPU executes the layer's dense + router kernels so the CPU
    /// page-fault + copy is hidden behind GPU work. The matching H2D copy is
    /// issued by `stage_pump_commit` right after the router sync. The two
    /// halves alternate per call; the previous half is safe to reuse because
    /// the router sync in between guarantees its H2D copy has completed.
    fn stage_pump_copy(&self, max_n: usize) -> Result<(), String> {
        if !self.pump_enabled {
            return Ok(());
        }
        if !self.pump_entries.borrow().is_empty() {
            return Ok(());
        }
        let batch: Vec<(u32, u32, u32)> = {
            let mut pending = self.pending_staging.borrow_mut();
            if pending.is_empty() {
                return Ok(());
            }
            let k = max_n.min(pending.len());
            pending.drain(..k).collect()
        };
        // The previous half's H2D copies now run on the copy queue, which is
        // not ordered by the compute-queue router sync: wait for them before
        // overwriting the ping-pong buffer.
        let t_cq0 = Instant::now();
        self.pump_wait()?;
        let t_cq = t_cq0.elapsed();
        let sb = self.slot_bytes;
        let parity = self.pump_parity.get();
        let base_addr = self.pump_pinned + (parity * PUMP_MAX * sb) as u64;
        let stats = self.perf.enabled;
        let cprof = std::env::var_os("HAOMANA_CPU_PROF").is_some();
        let t_stage = if stats || cprof { Some(Instant::now()) } else { None };
        if let Some(w) = &self.pump_worker {
            // Asynchronous stage: build the memcpy + H2D job list and hand it
            // to the worker thread. The pinned parity buffer is reused two
            // batches later, so wait only until the older batch has landed.
            w.wait_upto(1)?;
            let mut copies: Vec<(u64, usize, usize)> = Vec::with_capacity(batch.len() * 3);
            let mut jobs: Vec<(u64, u64, usize)> = Vec::with_capacity(batch.len());
            let mut entries = self.pump_entries.borrow_mut();
            for (i, &(layer, e, slot)) in batch.iter().enumerate() {
                let info = &self.expert_info[layer as usize];
                let e = e as usize;
                let off = (i * sb) as u64;
                let (gs, us, ds) = self.expert_src_slices(layer as usize, e);
                copies.push((off, gs.as_ptr() as usize, gs.len()));
                copies.push((off + info.gate_bytes as u64, us.as_ptr() as usize, us.len()));
                copies.push((off + info.gate_bytes as u64 + info.up_bytes as u64, ds.as_ptr() as usize, ds.len()));
                let pidx = parity * PUMP_MAX + i;
                jobs.push((self.slot_addr(slot as usize), base_addr + off, sb));
                entries.push((slot, pidx as u32));
            }
            drop(entries);
            w.submit_stage(base_addr, copies, jobs)?;
        } else {
            {
                use rayon::prelude::*;
                let mut tasks: Vec<(usize, &[u8])> = Vec::with_capacity(batch.len() * 3);
                for (i, &(layer, e, _slot)) in batch.iter().enumerate() {
                    let info = &self.expert_info[layer as usize];
                    let e = e as usize;
                    let dst = i * sb;
                    let (gs, us, ds) = self.expert_src_slices(layer as usize, e);
                    tasks.push((dst, gs));
                    tasks.push((dst + info.gate_bytes, us));
                    tasks.push((dst + info.gate_bytes + info.up_bytes, ds));
                }
                tasks.par_iter().for_each(|(off, src)| unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr as *mut u8).add(*off), src.len());
                });
            }
            let mut entries = self.pump_entries.borrow_mut();
            for (i, &(_layer, _e, slot)) in batch.iter().enumerate() {
                entries.push((slot, (parity * PUMP_MAX + i) as u32));
            }
        }
        let stage_el = t_stage.map(|t| t.elapsed());
        if stats {
            if let Some(el) = stage_el {
                self.perf.tok_stage_ns.set(self.perf.tok_stage_ns.get() + el.as_nanos() as u64);
            }
            self.perf.tok_miss_bytes.set(self.perf.tok_miss_bytes.get() + (batch.len() * sb) as u64);
        }
        if cprof {
            eprintln!(
                "[pump-copy] n={} copyq_wait={:.3} memcpy={:.3} ms async={}",
                batch.len(),
                t_cq.as_secs_f64() * 1e3,
                stage_el.map(|el| el.as_secs_f64() * 1e3).unwrap_or(0.0),
                self.pump_worker.is_some()
            );
        }
        self.pump_parity.set(1 - parity);
        Ok(())
    }

    /// Staging pump (phase 2): issue H2D copies for the experts copied into the
    /// pump buffer. Called right after the router sync, so the copies overlap
    /// routing/resolve and the CPU miss computation instead of delaying the
    /// router data.
    fn stage_pump_commit(&self) -> Result<(), String> {
        if !self.pump_enabled {
            return Ok(());
        }
        let entries = std::mem::take(&mut *self.pump_entries.borrow_mut());
        if entries.is_empty() {
            return Ok(());
        }
        let sb = self.slot_bytes;
        let stats = self.perf.enabled;
        let t_h2d = if stats { Some(Instant::now()) } else { None };
        let t_h2d_always = Instant::now();
        let n_ent = entries.len();
        if self.pump_worker.is_none() {
            // Worker path already submitted memcpy + DMA at stage_pump_copy.
            let jobs: Vec<(u64, u64, usize)> = entries
                .iter()
                .map(|&(slot, pidx)| {
                    (
                        self.slot_addr(slot as usize),
                        self.pump_pinned + (pidx as usize * sb) as u64,
                        sb,
                    )
                })
                .collect();
            for (dst, src, bytes) in jobs {
                self.be
                    .copy_h2d_async_copyq(dst, src as *const u8, bytes)
                    .map_err(|e| format!("pump stage expert: {e}"))?;
            }
        }
        if std::env::var_os("HAOMANA_CPU_PROF").is_some() {
            eprintln!(
                "[pump-commit] n={n_ent} ms={:.3}",
                t_h2d_always.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some(t) = t_h2d {
            self.perf.tok_h2d_ns.set(self.perf.tok_h2d_ns.get() + t.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    /// CPU expert computation for the misses of one layer: parallel GEMV over
    /// all miss rows (IQ4_XS gate/up, Q4_K down) with the reference bf16
    /// rounding points, returning the routing-weighted partial sum [n].
    /// Expert bytes come from the host RAM pool when present (loading missing
    /// experts from the mmap in parallel first), otherwise straight from the
    /// mmap.
    /// Best-effort readahead for the non-resident experts' mmap'd weights:
    /// first touch of a cold page is a serial disk read (`[cpu-prof]` cold
    /// calls run 1.8-4.5 ms vs ~0.2 ms warm). PrefetchVirtualMemory asks the OS
    /// to read the ranges in parallel just before the AVX2 kernels touch them.
    /// Opt-in `HAOMANA_CPU_PREFETCH=1` (default off, see the note below).
    fn prefetch_miss_weights(&self, info: &ExpertInfo, bases: &[(usize, usize, usize)]) {
        #[derive(Clone, Copy)]
        enum Mode {
            Off,
            Sync,
            Async,
        }
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("HAOMANA_CPU_PREFETCH").ok().as_deref() {
            Some("0") | Some("false") | Some("off") => Mode::Off,
            Some("sync") => Mode::Sync,
            _ => Mode::Async,
        });
        if matches!(mode, Mode::Off) || bases.is_empty() {
            return;
        }
        #[cfg(windows)]
        {
            #[repr(C)]
            struct Range {
                addr: *mut std::ffi::c_void,
                bytes: usize,
            }
            extern "system" {
                fn PrefetchVirtualMemory(
                    process: *mut std::ffi::c_void,
                    count: usize,
                    ranges: *const Range,
                    flags: u32,
                ) -> i32;
            }
            if matches!(mode, Mode::Sync) {
                let mut ranges: Vec<Range> = Vec::with_capacity(bases.len() * 3);
                for &(gp, up, dn) in bases {
                    ranges.push(Range { addr: gp as *mut _, bytes: info.gate_bytes });
                    ranges.push(Range { addr: up as *mut _, bytes: info.up_bytes });
                    ranges.push(Range { addr: dn as *mut _, bytes: info.down_bytes });
                }
                let _ = unsafe {
                    PrefetchVirtualMemory(-1isize as *mut std::ffi::c_void, ranges.len(), ranges.as_ptr(), 0)
                };
                return;
            }
            use std::sync::mpsc::{channel, Sender};
            static TX: std::sync::OnceLock<Sender<Vec<(usize, usize)>>> = std::sync::OnceLock::new();
            let tx = TX.get_or_init(|| {
                let (tx, rx) = channel::<Vec<(usize, usize)>>();
                let _ = std::thread::Builder::new()
                    .name("hm-prefetch".into())
                    .spawn(move || {
                        while let Ok(first) = rx.recv() {
                            let mut all = first;
                            while let Ok(more) = rx.try_recv() {
                                all.extend(more);
                            }
                            let ranges: Vec<Range> = all
                                .iter()
                                .map(|&(a, b)| Range { addr: a as *mut _, bytes: b })
                                .collect();
                            let _ = unsafe {
                                PrefetchVirtualMemory(
                                    -1isize as *mut std::ffi::c_void,
                                    ranges.len(),
                                    ranges.as_ptr(),
                                    0,
                                )
                            };
                        }
                    });
                tx
            });
            let mut msg: Vec<(usize, usize)> = Vec::with_capacity(bases.len() * 3);
            for &(gp, up, dn) in bases {
                msg.push((gp, info.gate_bytes));
                msg.push((up, info.up_bytes));
                msg.push((dn, info.down_bytes));
            }
            let _ = tx.send(msg);
        }
        #[cfg(not(windows))]
        {
            let _ = (info, bases);
        }
    }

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
        let mut bases_v: Vec<(usize, usize, usize)> = Vec::with_capacity(nm);
        for &(e, _) in misses {
            bases_v.push(self.expert_host_bases(layer, e));
        }
        let bases = std::sync::Arc::new(bases_v);
        self.prefetch_miss_weights(info, &bases);

        let tg0 = Instant::now();
        let pool_on = crate::cpu_pool::enabled();
        // Rows are grouped into chunks (a power-of-two divisor of ff) so each
        // task streams a block of consecutive rows. The AVX2 GEMV only
        // reaches DRAM bandwidth when there are many independent tasks in
        // flight (measured 10 GB/s at ~20 tasks vs 24 GB/s at ~80), so aim for
        // 16 tasks per rayon thread and cap a chunk at 128 rows. With the
        // dedicated pool (`cpu_pool`) chunks are 32 rows: tasks are stolen
        // dynamically so fine chunks keep every worker busy to the end.
        let chunk = if pool_on {
            ff.min(32).max(1)
        } else {
            let target = (16 * rayon::current_num_threads()).div_ceil((nm.max(1) * 2).min(128)).max(1);
            let mut chunks = 1usize;
            // 32-row chunks (2-8 KiB per task) keep all rayon threads busy for
            // nm=1 (the old 64-row floor capped the gate/up work at 16 tasks).
            while chunks * 2 <= target && ff % (chunks * 2) == 0 && ff / (chunks * 2) >= 32 {
                chunks *= 2;
            }
            (ff / chunks).max(1)
        };
        let mut gu = vec![0f32; nm * 2 * ff];
        let gu_chunks_per_mat = ff / chunk;
        if pool_on {
            let bases = bases.clone();
            let gu_base = gu.as_mut_ptr() as usize;
            crate::cpu_pool::run(nm * 2 * gu_chunks_per_mat, move |ci| unsafe {
                let m = ci / gu_chunks_per_mat;
                let r0 = (ci % gu_chunks_per_mat) * chunk;
                let mi = m / 2;
                let (gp, up_p, _) = bases[mi];
                let (ptr, rb) = if m & 1 == 0 { (gp, gate_rb) } else { (up_p, up_rb) };
                let slice = std::slice::from_raw_parts((ptr + r0 * rb) as *const u8, chunk * rb);
                let out = std::slice::from_raw_parts_mut((gu_base as *mut f32).add(ci * chunk), chunk);
                cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &xq, out);
            });
        } else {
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
        // Serial on purpose: each expert's activation is 512 values (a few µs);
        // a parallel dispatch for 1–3 experts costs more than it saves.
        let acts_q: Vec<cpu_gemv::Q8Vec> = (0..nm)
            .map(|mi| {
                let base = mi * 2 * ff;
                let acts: Vec<f32> = (0..ff)
                    .map(|j| {
                        let gv = gu[base + j];
                        let uv = gu[base + ff + j];
                        round_bf16(crate::weight::silu(gv) * uv)
                    })
                    .collect();
                cpu_gemv::quantize_q8(&acts)
            })
            .collect();
        let acts_q = std::sync::Arc::new(acts_q);
        let tacts = ta0.elapsed();
        let td0 = Instant::now();
        let dchunk = if pool_on {
            n.min(32).max(1)
        } else {
            let target = (16 * rayon::current_num_threads()).div_ceil(nm.max(1).min(128)).max(1);
            let mut chunks = 1usize;
            while chunks * 2 <= target && n % (chunks * 2) == 0 && n / (chunks * 2) >= 32 {
                chunks *= 2;
            }
            (n / chunks).max(1)
        };
        let mut downs = vec![0f32; nm * n];
        let dn_chunks_per_mat = n / dchunk;
        if pool_on {
            let bases = bases.clone();
            let acts_q = acts_q.clone();
            let downs_base = downs.as_mut_ptr() as usize;
            crate::cpu_pool::run(nm * dn_chunks_per_mat, move |ci| unsafe {
                let mi = ci / dn_chunks_per_mat;
                let r0 = (ci % dn_chunks_per_mat) * dchunk;
                let (_, _, dp) = bases[mi];
                let slice = std::slice::from_raw_parts((dp + r0 * down_rb) as *const u8, dchunk * down_rb);
                let out = std::slice::from_raw_parts_mut((downs_base as *mut f32).add(ci * dchunk), dchunk);
                cpu_gemv::gemv_q4_k_q8(slice, dchunk, &acts_q[mi], out);
            });
        } else {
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

    /// CPU expert computation for a multi-token window (verify/prefill): the
    /// misses of all `m` tokens are merged so an expert selected by several
    /// tokens is read from RAM and evaluated once (shared weight rows), with
    /// one rayon dispatch per stage instead of one per token. Returns the
    /// routing-weighted partial sum [n] for each token. Numerics per token are
    /// identical to `cpu_experts_partial`.
    fn cpu_experts_partial_mt(
        &self,
        layer: usize,
        mixed_hosts: &[&[f32]],
        misses: &[Vec<(usize, f32)>],
    ) -> Result<Vec<Vec<f32>>, String> {
        use rayon::prelude::*;
        let t_entry = Instant::now();
        let info = &self.expert_info[layer];
        if info.gate_ty != 23 || info.up_ty != 23 || info.down_ty != 12 {
            return Err(format!(
                "cpu experts L{layer}: unexpected types gate={} up={} down={}",
                info.gate_ty, info.up_ty, info.down_ty
            ));
        }
        let ff = info.ff;
        let n = info.hidden;
        let m = misses.len();
        let mut partials: Vec<Vec<f32>> = (0..m).map(|_| vec![0f32; n]).collect();
        if misses.iter().all(|ms| ms.is_empty()) {
            return Ok(partials);
        }
        let n_exp = self.model.cfg.n_expert;
        let mut idx_of = vec![u32::MAX; n_exp];
        let mut uniq: Vec<usize> = Vec::new();
        let mut uses: Vec<Vec<(usize, f32, usize)>> = Vec::new();
        let mut pair_tok: Vec<usize> = Vec::new();
        let mut pair_w: Vec<f32> = Vec::new();
        for (t, ms) in misses.iter().enumerate() {
            for &(e, w) in ms.iter() {
                let mut u = idx_of[e];
                if u == u32::MAX {
                    u = uniq.len() as u32;
                    idx_of[e] = u;
                    uniq.push(e);
                    uses.push(Vec::new());
                }
                let pid = pair_tok.len();
                pair_tok.push(t);
                pair_w.push(w);
                uses[u as usize].push((t, w, pid));
            }
        }
        let nu = uniq.len();
        let np = pair_tok.len();
        let gate_rb = info.gate_rb;
        let up_rb = info.up_rb;
        let down_rb = info.down_rb;
        let xqs: std::sync::Arc<Vec<cpu_gemv::Q8Vec>> = std::sync::Arc::new(
            mixed_hosts.iter().map(|x| cpu_gemv::quantize_q8(&x[..n])).collect(),
        );
        let bases: std::sync::Arc<Vec<(usize, usize, usize)>> =
            std::sync::Arc::new(uniq.iter().map(|&e| self.expert_host_bases(layer, e)).collect());
        self.prefetch_miss_weights(info, &bases);
        let uses = std::sync::Arc::new(uses);
        let cprof = std::env::var_os("HAOMANA_CPU_PROF").is_some();
        let t_setup = t_entry.elapsed();
        let tc0 = Instant::now();
        // Multi-token (verify/prefill) path: opt-in only. Measured on 2026-12-27
        // (MTP timing ABBA) verify median 47.08->48.11 / 41.5->43.1 ms with the
        // pool on, so keep rayon here by default (HAOMANA_CPU_POOL_MT=1 tests it).
        let pool_on = crate::cpu_pool::enabled()
            && matches!(
                std::env::var("HAOMANA_CPU_POOL_MT").ok().as_deref(),
                Some("1") | Some("true") | Some("on")
            );
        let chunk = if pool_on {
            ff.min(32).max(1)
        } else {
            // Aim for 16 tasks per rayon thread across experts x matrices, and
            // cap a chunk at 128 rows so memory-level parallelism saturates.
            let target = (16 * rayon::current_num_threads()).div_ceil((nu.max(1) * 2).min(128)).max(1);
            let mut chunks = 1usize;
            // Allow 32-row chunks (was 64): for small nu the task count becomes
            // a multiple of the thread count instead of leaving a long tail
            // (e.g. nu=3: 24 tasks on 16 threads -> 48 tasks = 3 per thread).
            while chunks * 2 <= target && ff % (chunks * 2) == 0 && ff / (chunks * 2) >= 32 {
                chunks *= 2;
            }
            (ff / chunks).max(1)
        };
        let gcp = ff / chunk;
        // Reused thread-local scratch for gu/dn (pure overwrite per call):
        // avoids allocating and zero-filling ~1.5 MiB per layer per verify round.
        thread_local! {
            static CPU_MT_GU: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            static CPU_MT_DN: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let gulen = np * 2 * ff;
        let gu_ptr = CPU_MT_GU.with(|c| {
            let mut v = c.borrow_mut();
            if v.len() < gulen { v.resize(gulen, 0.0); }
            v.as_mut_ptr()
        });
        let gu_base = gu_ptr as usize;
        if pool_on {
            let bases = bases.clone();
            let uses = uses.clone();
            let xqs = xqs.clone();
            crate::cpu_pool::run(nu * 2 * gcp, move |ci| unsafe {
                let u = ci / (2 * gcp);
                let rem = ci % (2 * gcp);
                let mat = rem / gcp;
                let r0 = (rem % gcp) * chunk;
                let (gp, up_p, _) = bases[u];
                let (ptr, rb) = if mat == 0 { (gp, gate_rb) } else { (up_p, up_rb) };
                let slice = std::slice::from_raw_parts((ptr + r0 * rb) as *const u8, chunk * rb);
                let uz = &uses[u];
                let mut q0 = 0usize;
                while q0 < uz.len() {
                    let q1 = (q0 + 4).min(uz.len());
                    let nq = q1 - q0;
                    if nq == 1 {
                        let (t, _, pid) = uz[q0];
                        let idx = pid * 2 * ff + mat * ff + r0;
                        let out = std::slice::from_raw_parts_mut((gu_base as *mut f32).add(idx), chunk);
                        cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &xqs[t], out);
                    } else {
                        let mut qrefs: Vec<&cpu_gemv::Q8Vec> = Vec::with_capacity(nq);
                        let mut outs: Vec<&mut [f32]> = Vec::with_capacity(nq);
                        for &(t, _, pid) in uz[q0..q1].iter() {
                            qrefs.push(&xqs[t]);
                            let idx = pid * 2 * ff + mat * ff + r0;
                            outs.push(std::slice::from_raw_parts_mut((gu_base as *mut f32).add(idx), chunk));
                        }
                        cpu_gemv::gemv_iq4_xs_q8_multi(slice, chunk, &qrefs, &mut outs);
                    }
                    q0 = q1;
                }
            });
        } else {
            let bases = &*bases;
            let uses = &*uses;
            let xqs = &*xqs;
            (0..nu * 2 * gcp).into_par_iter().for_each(|ci| {
                let u = ci / (2 * gcp);
                let rem = ci % (2 * gcp);
                let mat = rem / gcp;
                let r0 = (rem % gcp) * chunk;
                let (gp, up_p, _) = bases[u];
                let (ptr, rb) = if mat == 0 { (gp, gate_rb) } else { (up_p, up_rb) };
                let slice = unsafe { std::slice::from_raw_parts((ptr + r0 * rb) as *const u8, chunk * rb) };
                let uz = &uses[u];
                let mut q0 = 0usize;
                while q0 < uz.len() {
                    let q1 = (q0 + 4).min(uz.len());
                    let nq = q1 - q0;
                    if nq == 1 {
                        let (t, _, pid) = uz[q0];
                        let idx = pid * 2 * ff + mat * ff + r0;
                        let out =
                            unsafe { std::slice::from_raw_parts_mut((gu_base as *mut f32).add(idx), chunk) };
                        cpu_gemv::gemv_iq4_xs_q8(slice, chunk, &xqs[t], out);
                    } else {
                        let mut qrefs: Vec<&cpu_gemv::Q8Vec> = Vec::with_capacity(nq);
                        let mut outs: Vec<&mut [f32]> = Vec::with_capacity(nq);
                        for &(t, _, pid) in uz[q0..q1].iter() {
                            qrefs.push(&xqs[t]);
                            let idx = pid * 2 * ff + mat * ff + r0;
                            outs.push(unsafe {
                                std::slice::from_raw_parts_mut((gu_base as *mut f32).add(idx), chunk)
                            });
                        }
                        cpu_gemv::gemv_iq4_xs_q8_multi(slice, chunk, &qrefs, &mut outs);
                    }
                    q0 = q1;
                }
            });
        }
        let tgu = tc0.elapsed();
        let gu = unsafe { std::slice::from_raw_parts(gu_ptr as *const f32, gulen) };
        let ta0 = Instant::now();
        let act_qs: Vec<cpu_gemv::Q8Vec> = if pool_on {
            let mut slots: Vec<Option<cpu_gemv::Q8Vec>> = (0..np).map(|_| None).collect();
            let slots_base = slots.as_mut_ptr() as usize;
            let gu_s_base = gu.as_ptr() as usize;
            crate::cpu_pool::run(np, move |pid| unsafe {
                let gu_s = std::slice::from_raw_parts(gu_s_base as *const f32, gulen);
                let gb = pid * 2 * ff;
                let acts: Vec<f32> = (0..ff)
                    .map(|j| {
                        let gv = gu_s[gb + j];
                        let uv = gu_s[gb + ff + j];
                        round_bf16(crate::weight::silu(gv) * uv)
                    })
                    .collect();
                *((slots_base as *mut Option<cpu_gemv::Q8Vec>).add(pid)) =
                    Some(cpu_gemv::quantize_q8(&acts));
            });
            slots.into_iter().map(|o| o.unwrap()).collect()
        } else {
            let mut slots: Vec<Option<cpu_gemv::Q8Vec>> = (0..np).map(|_| None).collect();
            {
                let gu = &gu;
                slots.par_iter_mut().enumerate().for_each(|(pid, slot)| {
                    let gb = pid * 2 * ff;
                    let acts: Vec<f32> = (0..ff)
                        .map(|j| {
                            let gv = gu[gb + j];
                            let uv = gu[gb + ff + j];
                            round_bf16(crate::weight::silu(gv) * uv)
                        })
                        .collect();
                    *slot = Some(cpu_gemv::quantize_q8(&acts));
                });
            }
            slots.into_iter().map(|o| o.unwrap()).collect()
        };
        let tacts = ta0.elapsed();
        let dchunk = if pool_on {
            n.min(32).max(1)
        } else {
            let target = (16 * rayon::current_num_threads()).div_ceil(nu.max(1).min(128)).max(1);
            let mut chunks = 1usize;
            while chunks * 2 <= target && n % (chunks * 2) == 0 && n / (chunks * 2) >= 64 {
                chunks *= 2;
            }
            (n / chunks).max(1)
        };
        let dcp = n / dchunk;
        let dn_ptr = CPU_MT_DN.with(|c| {
            let mut v = c.borrow_mut();
            if v.len() < np * n { v.resize(np * n, 0.0); }
            v.as_mut_ptr()
        });
        let dn = unsafe { std::slice::from_raw_parts(dn_ptr as *const f32, np * n) };
        let dn_base = dn_ptr as usize;
        let td0 = Instant::now();
        if pool_on {
            let bases = bases.clone();
            let uses = uses.clone();
            let act_qs = std::sync::Arc::new(act_qs);
            crate::cpu_pool::run(nu * dcp, move |ci| unsafe {
                let u = ci / dcp;
                let r0 = (ci % dcp) * dchunk;
                let (_, _, dp) = bases[u];
                let slice = std::slice::from_raw_parts((dp + r0 * down_rb) as *const u8, dchunk * down_rb);
                let uz = &uses[u];
                let mut q0 = 0usize;
                while q0 < uz.len() {
                    let q1 = (q0 + 4).min(uz.len());
                    let nq = q1 - q0;
                    if nq == 1 {
                        let (_, _, pid) = uz[q0];
                        let idx = pid * n + r0;
                        let out = std::slice::from_raw_parts_mut((dn_base as *mut f32).add(idx), dchunk);
                        cpu_gemv::gemv_q4_k_q8(slice, dchunk, &act_qs[pid], out);
                    } else {
                        let mut qrefs: Vec<&cpu_gemv::Q8Vec> = Vec::with_capacity(nq);
                        let mut outs: Vec<&mut [f32]> = Vec::with_capacity(nq);
                        for &(_, _, pid) in uz[q0..q1].iter() {
                            qrefs.push(&act_qs[pid]);
                            let idx = pid * n + r0;
                            outs.push(std::slice::from_raw_parts_mut((dn_base as *mut f32).add(idx), dchunk));
                        }
                        cpu_gemv::gemv_q4_k_q8_multi(slice, dchunk, &qrefs, &mut outs);
                    }
                    q0 = q1;
                }
            });
        } else {
            let bases = &*bases;
            let uses = &*uses;
            let act_qs = &act_qs;
            (0..nu * dcp).into_par_iter().for_each(|ci| {
                let u = ci / dcp;
                let r0 = (ci % dcp) * dchunk;
                let (_, _, dp) = bases[u];
                let slice = unsafe { std::slice::from_raw_parts((dp + r0 * down_rb) as *const u8, dchunk * down_rb) };
                let uz = &uses[u];
                let mut q0 = 0usize;
                while q0 < uz.len() {
                    let q1 = (q0 + 4).min(uz.len());
                    let nq = q1 - q0;
                    if nq == 1 {
                        let (_, _, pid) = uz[q0];
                        let aq = &act_qs[pid];
                        let idx = pid * n + r0;
                        let out =
                            unsafe { std::slice::from_raw_parts_mut((dn_base as *mut f32).add(idx), dchunk) };
                        cpu_gemv::gemv_q4_k_q8(slice, dchunk, aq, out);
                    } else {
                        let mut qrefs: Vec<&cpu_gemv::Q8Vec> = Vec::with_capacity(nq);
                        let mut outs: Vec<&mut [f32]> = Vec::with_capacity(nq);
                        for &(_, _, pid) in uz[q0..q1].iter() {
                            qrefs.push(&act_qs[pid]);
                            let idx = pid * n + r0;
                            outs.push(unsafe {
                                std::slice::from_raw_parts_mut((dn_base as *mut f32).add(idx), dchunk)
                            });
                        }
                        cpu_gemv::gemv_q4_k_q8_multi(slice, dchunk, &qrefs, &mut outs);
                    }
                    q0 = q1;
                }
            });
        }
        let tdn = td0.elapsed();
        let tsp0 = Instant::now();
        if np > 0 {
            // Group the (expert, token) pairs by token and accumulate each
            // token's partial in parallel; per-token pair order stays ascending
            // (bitwise identical to the serial loop).
            let mut by_tok: Vec<Vec<(usize, f32)>> = (0..m).map(|_| Vec::new()).collect();
            for pid in 0..np {
                by_tok[pair_tok[pid]].push((pid, pair_w[pid]));
            }
            partials.par_iter_mut().enumerate().for_each(|(t, p)| {
                for &(pid, w) in by_tok[t].iter() {
                    let d = &dn[pid * n..(pid + 1) * n];
                    for j in 0..n {
                        p[j] += w * d[j];
                    }
                }
            });
        }
        let tsum = tsp0.elapsed();
        if cprof {
            eprintln!(
                "[cpu-prof-mt] L{layer} nu={nu} np={np} setup={:.2} gu={:.2} acts={:.2} dn={:.2} sum={:.2} total={:.2} ms",
                t_setup.as_secs_f64() * 1e3,
                tgu.as_secs_f64() * 1e3,
                tacts.as_secs_f64() * 1e3,
                tdn.as_secs_f64() * 1e3,
                tsum.as_secs_f64() * 1e3,
                t_entry.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok(partials)
    }

    /// Await all staged copies for this token and release the in-flight slot
    /// guards. With the background worker a Finish message drains the staging
    /// queue; otherwise drain any lists submitted directly.
    /// Release the per-token in-flight slot guards once all synchronous
    /// staging copies have completed.
    /// Wait for all staging-pump DMA batches submitted so far to land.
    fn pump_wait(&self) -> Result<(), String> {
        if let Some(w) = &self.pump_worker {
            w.wait()?;
        }
        // Also drain anything the main thread itself appended to the copy
        // queue (flush_staging leftovers, pool experts); the worker is idle
        // here so this is safe and preserves the old stage_wait guarantee.
        self.be.copyq_sync().map_err(|e| e.to_string())?;
        Ok(())
    }

    fn stage_wait(&self) -> Result<(), String> {
        // Staging H2D copies run on the copy-engine queue; make sure they have
        // landed before the slots become visible to the cache.
        self.pump_wait()?;
        // Slots whose copies are still queued in `pending_staging` or waiting
        // in the pump buffer have not been issued to VRAM yet: keep them
        // in-flight (hidden from resolve and protected from eviction) until a
        // later stage_wait, when their copies have landed.
        let mut wait = vec![false; self.cache_inflight.borrow().len()];
        for &(_, _, slot) in self.pending_staging.borrow().iter() {
            if let Some(f) = wait.get_mut(slot as usize) {
                *f = true;
            }
        }
        for &(slot, _) in self.pump_entries.borrow().iter() {
            if let Some(f) = wait.get_mut(slot as usize) {
                *f = true;
            }
        }
        let mut inflight = self.cache_inflight.borrow_mut();
        for (i, f) in inflight.iter_mut().enumerate() {
            if !wait[i] {
                *f = false;
            }
        }
        Ok(())
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.cache_hits.get(), self.cache_misses.get())
    }

    /// Expert-residency snapshot for the web UI: per-layer bitmask of the
    /// 256 experts currently resident in the VRAM cache (bit e of layer l is
    /// set when expert e of layer l occupies a cache slot). Derived from
    /// `cache_slot_key` (the live slot table), so it reflects real residency
    /// and updates as experts are admitted / evicted.
    pub fn expert_residency(&self) -> Vec<[u64; 4]> {
        let n_layer = self.model.cfg.n_layer;
        let mut out = vec![[0u64; 4]; n_layer];
        let sk = self.cache_slot_key.borrow();
        for k in sk.iter().flatten() {
            let l = (*k >> 8) as usize;
            let e = (*k & 0xff) as usize;
            if l < n_layer && e < 256 {
                out[l][e >> 6] |= 1u64 << (e & 63);
            }
        }
        out
    }

    /// Load-time constants for the telemetry payload.
    pub fn telemetry_meta(&self) -> (usize, usize, usize, usize, usize, usize, bool) {
        let cfg = &self.model.cfg;
        (
            cfg.n_layer,
            cfg.n_expert,
            cfg.hidden_size,
            self.cache_slots.get(),
            self.cache_pool_start,
            self.ctx_capacity,
            self.mtp_enabled,
        )
    }

    /// Bytes of VRAM the engine budgeted for itself at load time.
    pub fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget
    }

    /// Memory layout for the telemetry payload: `(dense_bytes, slot_bytes,
    /// pool_end)` — dense weights, size of one expert cache slot, and the
    /// current end of the shared pool range.
    pub fn mem_info(&self) -> (usize, usize, usize) {
        (self.dense_bytes, self.slot_bytes, self.cache_pool_end.get())
    }

    /// Whether P0.2 counters are enabled (`HAOMANA_STATS=1`).
    pub fn stats_enabled(&self) -> bool {
        self.perf.enabled
    }

    /// Drain per-kernel launch counters (only populated with HAOMANA_LAUNCH_PROF=1).
    pub fn launch_prof_take(&self) -> Vec<(String, u64)> {
        self.be.launch_prof_take()
    }

    /// Human/JSON stats line for the tokens since the last call (resets the
    /// accumulators so `haomana-native` can report per request). `None` when
    /// stats are disabled.
    pub fn stats_take(&self) -> Option<String> {
        if !self.perf.enabled || self.perf.tokens.get() == 0 {
            return None;
        }
        let p = &self.perf;
        let n = p.tokens.get().max(1) as f64;
        let tot = (p.sum_hits.get() + p.sum_misses.get()).max(1) as f64;
        let token_ms = p.sum_token_ns.get() as f64 / n / 1e6;
        let seg: Vec<f64> = (0..8).map(|i| p.sum_seg_ns[i].get() as f64 / n / 1e6).collect();
        let dense_ms = seg[0] + seg[1] + seg[2] + seg[3] + seg[4] + seg[6];
        let line = format!(
            "{{\"tokens\":{},\"token_ms\":{:.3},\"tok_s\":{:.2},\"hit_rate\":{:.4},\"stage_ms\":{:.3},\"h2d_ms\":{:.3},\"cpu_ms\":{:.3},\"head_ms\":{:.3},\"moe_ms\":{:.3},\"dense_ms\":{:.3},\"miss_mb_per_tok\":{:.2},\"launches\":{:.1},\"barriers\":{:.1},\"bus_moved\":{},\"bus_offered\":{},\"seg_ms\":{{\"gr1\":{:.3},\"gdn\":{:.3},\"qsa\":{:.3},\"grw1\":{:.3},\"gr2\":{:.3},\"moe\":{:.3},\"grw2\":{:.3},\"head\":{:.3}}}}}",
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
            self.bus_moved.get(),
            self.bus_offered.get(),
            seg[0], seg[1], seg[2], seg[3], seg[4], seg[5], seg[6], seg[7],
        );
        self.bus_moved.set(0);
        self.bus_offered.set(0);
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

    /// Decode MoE router/shared-gate-up split: eligible when the moe1 batch is
    /// an ESIMD-batch of 3 descriptors [router (BF16), shared gate, shared up].
    /// The router runs alone first; the shared gate/up GEMMs are launched after
    /// the router D2H copies and overlap the host routing window.
    fn moe_overlap_split(&self, layer: usize) -> bool {
        if matches!(
            std::env::var("HAOMANA_MOE_OVERLAP").as_deref(),
            Ok("0") | Ok("false") | Ok("off")
        ) {
            return false;
        }
        let b = &self.batches[layer].moe1;
        self.sycl_dense
            && self.sycl_batch
            && b.oks
            && b.ndesc == 3
            && b.tys[0] == 30
            && b.tys[1] == 8
            && b.tys[2] == 8
    }

    fn moe_layer_dev(&self, layer: usize) -> Result<(), String> {
        // Wave 1: router + shared gate/up in one batch launch; the host waits
        // for the router logits (and a copy of `mixed` on the CPU-expert path).
        // With the ESIMD batch the router is launched alone so the shared
        // gate/up can run while the host routes (see `moe_layer_dev_post`).
        let split = self.moe_overlap_split(layer);
        if split {
            self.launch_batch_range(&self.batches[layer].moe1, 0, 1, 0)?;
        } else {
            self.launch_batch(&self.batches[layer].moe1, 0)?;
        }
        self.fm();
        self.bar()?;
        self.fm();
        // Overlap the staging copy of experts admitted in the previous layer
        // with the GPU running this layer's dense + router kernels.
        self.stage_pump_copy(PUMP_MAX)?;
        self.moe_layer_dev_post(layer, &self.ws, &self.admit_left, split)
    }

    /// MoE routing, expert compute and combine for one token whose router logits
    /// and shared gate/up projections are already in `ws`.
    fn moe_layer_dev_post(&self, layer: usize, ws: &Ws, admit_cell: &Cell<usize>, split: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;
        let topk = cfg.n_expert_used;
        let n_exp = cfg.n_expert;
        let lw = &self.layers[layer];
        let mw = lw.moe;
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
        if split {
            // The router has its own launch: order the D2H copies with a
            // timestamp, put the shared gate/up GEMMs on the queue right after
            // it, and wait only for the copies (device timestamp) so the GPU
            // computes the shared expert while the host routes.
            let ts_ptr = (self.pinned_seq + (ROUTER_TS_SLOT as u64) * 8) as *const u64;
            let ts_prev = unsafe { std::ptr::read_volatile(ts_ptr) };
            self.bar()?;
            let ts_ok = self
                .be
                .append_timestamp(self.pinned_seq + (ROUTER_TS_SLOT as u64) * 8)
                .is_ok();
            self.launch_batch_range(&self.batches[layer].moe1, 1, 3, 0)?;
            self.fm();
            let mut spun = false;
            if ts_ok {
                let t0 = Instant::now();
                let mut spins = 0u32;
                while unsafe { std::ptr::read_volatile(ts_ptr) } == ts_prev {
                    if t0.elapsed() > std::time::Duration::from_secs(5) {
                        break;
                    }
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins % 4096 == 0 {
                        std::thread::yield_now();
                    }
                }
                spun = unsafe { std::ptr::read_volatile(ts_ptr) } != ts_prev;
            }
            if !spun {
                self.be.sync_inner().map_err(|e| e.to_string())?;
            }
            self.fm();
        } else {
            self.be.sync_inner().map_err(|e| e.to_string())?;
            self.fm();
        }
        // Issue the H2D copies for the experts the staging pump moved into the
        // pinned buffer during the dense window; they overlapped the router sync.
        self.stage_pump_commit()?;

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
            let mut buf = [0u8; 8];
            let k = topk.min(8);
            for i in 0..k {
                buf[i] = sel[i] as u8;
            }
            if self.batch_mode.get() {
                let mut br = self.batch_routes.borrow_mut();
                let slot = self.batch_route_slot.get();
                if let Some(r) = br.get_mut(slot) {
                    r.extend_from_slice(&buf[..k]);
                }
            } else if let Some(f) = self.route_trace.borrow_mut().as_mut() {
                let _ = f.write_all(&buf[..k]);
            }
        }

        if cpu_path {
            let mut heat = self.heat.borrow_mut();
            for &e in sel {
                let h = &mut heat[layer][e];
                *h = h.saturating_add(1);
            }
            drop(heat);
            self.bump_freq(layer, sel);
        }
        self.fm();

        // Resolve selected experts: GPU hits (bases + weights) and misses.
        let info = &self.expert_info[layer];
        let (mut hit_bases, mut hit_weights, mut misses): (Vec<u64>, Vec<f32>, Vec<(usize, f32)>) = if cpu_path {
            self.resolve_experts_cpu(layer, sel, &weights, admit_cell)
        } else {
            let bases = self.resolve_experts_stream(layer, sel)?;
            (bases, weights.clone(), Vec::new())
        };
        // B1 pilot: misses whose expert blob sits in the pinned host pool are
        // appended to the GPU hit list; the routed MoE kernels read those
        // weights straight from pinned host memory over PCIe, while the CPU
        // computes the remaining misses in parallel (cost split).
        if cpu_path && self.bus_misses && !misses.is_empty() && self.host_pool_pinned_slots > 0 {
            let offered = misses.len() as u64;
            let mut keep = Vec::with_capacity(misses.len());
            for &(e, w) in misses.iter() {
                if let Some(s) = self.host_pool_pinned_slot(layer, e) {
                    hit_bases.push(self.pool_ptr(s));
                    hit_weights.push(w);
                } else {
                    keep.push((e, w));
                }
            }
            let moved = offered - keep.len() as u64;
            self.bus_offered.set(self.bus_offered.get() + offered);
            self.bus_moved.set(self.bus_moved.get() + moved);
            misses = keep;
        }
        if cpu_path && !misses.is_empty() {
            let mut ml = vec![std::mem::take(&mut misses)];
            let mut hb = vec![std::mem::take(&mut hit_bases)];
            let mut hw = vec![std::mem::take(&mut hit_weights)];
            self.offload_gpu_misses(layer, &mut ml, &mut hb, &mut hw)?;
            misses = ml.pop().unwrap();
            hit_bases = hb.pop().unwrap();
            hit_weights = hw.pop().unwrap();
        }
        self.fm();
        let h = hit_bases.len();
        let use_cpu = !misses.is_empty();
        // Kick off the DMA for experts admitted this layer right away so the
        // copy overlaps the GPU routed compute and the CPU expert path. With
        // the staging pump enabled the copy is deferred to the next layer's
        // dense window instead.
        if use_cpu && !self.pump_enabled {
            self.flush_staging()?;
        }

        // SYCL/ESIMD routed MoE decode kernels (Plan B): gate/up IQ4_XS fused
        // with the SiLU*gate activation, and Q4_K down + shared Q8_0 down.
        // The expert record bases and routing weights are passed as kernel
        // arguments (h <= 8), so the host needs no H2D copies or barrier here.
        let esimd_moe = self.sycl_dense
            && self.sycl_moe
            && h > 0
            && h <= 8
            && info.gate_ty == 23
            && info.up_ty == 23
            && info.down_ty == 12
            && info.ff == ff
            && n % 256 == 0
            && ff % 256 == 0
            && n % 4 == 0
            && ff % 2 == 0
            && hit_bases.iter().all(|b| (b & 15) == 0)
            && (ws.gu & 15) == 0
            && (ws.acts & 15) == 0
            && (ws.downs & 15) == 0
            && (ws.mixed & 15) == 0;
        if h > 0 && !esimd_moe {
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

        // P1-5 fused MoE mega-kernel: one persistent-grid launch does
        // gate/up+act, down and combine with software grid barriers. Skipped
        // when the CPU contributes a partial (use_cpu), where the host needs
        // to finish the CPU experts before combine and the separate path
        // overlaps that with the GPU down kernel.
        let moe_mega = esimd_moe
            && self.moe_mega_on
            && h > 0
            && h <= 8
            && self.moe_mega_bar != 0;
        if moe_mega {
            let bsel = |i: usize| -> u64 { if i < h { hit_bases[i] } else { 0 } };
            let wsel = |i: usize| -> f32 { if i < h { hit_weights[i] } else { 0.0 } };
            let gen = self.moe_mega_gen.get().wrapping_add(1);
            self.moe_mega_gen.set(gen);
            let mut args = vec![
                KernelArg::Ptr(ws.acts),
                KernelArg::Ptr(ws.mixed),
                KernelArg::U64(bsel(0)),
                KernelArg::U64(bsel(1)),
                KernelArg::U64(bsel(2)),
                KernelArg::U64(bsel(3)),
                KernelArg::U64(bsel(4)),
                KernelArg::U64(bsel(5)),
                KernelArg::U64(bsel(6)),
                KernelArg::U64(bsel(7)),
                KernelArg::U32(n as u32),
                KernelArg::U32(ff as u32),
                KernelArg::U32(h as u32),
                KernelArg::U32(info.gate_bytes as u32),
                KernelArg::U32(info.gate_rb as u32),
                KernelArg::Ptr(ws.gu),
                KernelArg::Ptr(lw.gil),
                KernelArg::Ptr(ws.g_gate),
                KernelArg::U32((2 * topk * ff) as u32),
                KernelArg::U32((h * ff) as u32),
                KernelArg::Ptr(ws.downs),
                KernelArg::Ptr(mw.down.ptr),
                KernelArg::U32((info.gate_bytes + info.up_bytes) as u32),
                KernelArg::U32(mw.down.row_bytes as u32),
                KernelArg::U32(info.down_rb as u32),
                KernelArg::Ptr(ws.block_out),
                KernelArg::Ptr(self.pinned_cpu_partial),
                KernelArg::U32(use_cpu as u32),
                KernelArg::F32(wsel(0)),
                KernelArg::F32(wsel(1)),
                KernelArg::F32(wsel(2)),
                KernelArg::F32(wsel(3)),
                KernelArg::F32(wsel(4)),
                KernelArg::F32(wsel(5)),
                KernelArg::F32(wsel(6)),
                KernelArg::F32(wsel(7)),
                KernelArg::Ptr(self.moe_mega_bar),
                KernelArg::U32(gen),
                KernelArg::U32(self.moe_mega_grid),
                KernelArg::U32(self.moe_mega_spins),
                KernelArg::Ptr(self.moe_mega_hflag),
            ];
            self.be
                .launch_wg(
                    "esimd_moe_mega",
                    &args,
                    [self.moe_mega_grid, 1, 1],
                    32,
                )
                .map_err(|e| format!("esimd_moe_mega: {e}"))?;
            self.fm();
            self.bar()?;
            self.fm();
        }
        // routed gate/up for the h resident experts (compressed [gate(h)|up(h)])
        if h > 0 && esimd_moe && !moe_mega {
            let bsel = |i: usize| -> u64 { if i < h { hit_bases[i] } else { 0 } };
            let args = [
                KernelArg::Ptr(ws.acts),
                KernelArg::Ptr(ws.mixed),
                KernelArg::U64(bsel(0)),
                KernelArg::U64(bsel(1)),
                KernelArg::U64(bsel(2)),
                KernelArg::U64(bsel(3)),
                KernelArg::U64(bsel(4)),
                KernelArg::U64(bsel(5)),
                KernelArg::U64(bsel(6)),
                KernelArg::U64(bsel(7)),
                KernelArg::U32(n as u32),
                KernelArg::U32(ff as u32),
                KernelArg::U32(h as u32),
                KernelArg::U32(info.gate_bytes as u32),
                KernelArg::U32(info.gate_rb as u32),
                KernelArg::Ptr(ws.gu),
                KernelArg::Ptr(lw.gil),
                KernelArg::Ptr(ws.g_gate),
                KernelArg::U32((2 * topk * ff) as u32),
                KernelArg::U32((h * ff) as u32),
            ];
            // 4-row variant measured slower at decode geometry (h=8: 29.4 us
            // vs 27.7 us for the 2-row kernel, 303 vs 322 GB/s): opt-in only.
            let r4 = std::env::var("HAOMANA_MOE_GU_R4").ok().as_deref() == Some("1");
            if r4 && h == 8 && ff % 4 == 0 {
                // P1-6: 4 rows/thread (1024 threads = 32 WGs, one wave).
                self.be
                    .launch_wg(
                        "esimd_moe_gu_act_r4",
                        &args,
                        [((h * ff / 4).div_ceil(32) + 2) as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("esimd_moe_gu_act_r4: {e}"))?;
            } else {
                self.be
                    .launch_wg(
                        "esimd_moe_gu_act",
                        &args,
                        [((h * ff / 2).div_ceil(32) + 2) as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("esimd_moe_gu_act: {e}"))?;
            }
            self.fm();
            self.bar()?;
            self.fm();
        } else if h > 0 && !moe_mega {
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
        // With the ESIMD MoE kernels the routed act (inside gate/up) and the
        // shared act + shared gate (extra work-groups of the same kernel) are
        // all done, so the OpenCL act/all launcher is skipped entirely.
        if !esimd_moe && !moe_mega {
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
        }
        // routed down (h experts, Q4_K) + shared down (Q8_0) in one launch
        if esimd_moe && !moe_mega {
            let bsel = |i: usize| -> u64 { if i < h { hit_bases[i] } else { 0 } };
            self.be
                .launch_wg(
                    "esimd_moe_down",
                    &[
                        KernelArg::Ptr(ws.downs),
                        KernelArg::Ptr(ws.acts),
                        KernelArg::U64(bsel(0)),
                        KernelArg::U64(bsel(1)),
                        KernelArg::U64(bsel(2)),
                        KernelArg::U64(bsel(3)),
                        KernelArg::U64(bsel(4)),
                        KernelArg::U64(bsel(5)),
                        KernelArg::U64(bsel(6)),
                        KernelArg::U64(bsel(7)),
                        KernelArg::Ptr(mw.down.ptr),
                        KernelArg::U32((info.gate_bytes + info.up_bytes) as u32),
                        KernelArg::U32(mw.down.row_bytes as u32),
                        KernelArg::U32(ff as u32),
                        KernelArg::U32(n as u32),
                        KernelArg::U32(h as u32),
                        KernelArg::U32(info.down_rb as u32),
                    ],
                    [((h + 1) * n).div_ceil(128) as u32, 1, 1],
                    32,
                )
                .map_err(|e| format!("esimd_moe_down: {e}"))?;
        } else if !moe_mega {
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
        }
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
            if moe_mega {
                // The mega-kernel reads the partial directly from pinned host
                // memory and waits for this host flag in phase 2; publishing
                // the flag after the partial copy avoids any H2D copy command
                // (the copy queue may be busy with expert staging) and lets
                // the CPU experts overlap the whole GPU routed compute.
                clflush_host(self.pinned_cpu_partial as *const u8, n * 4);
                let gen = self.moe_mega_gen.get();
                unsafe {
                    std::ptr::write_volatile(self.moe_mega_hflag as *mut u32, gen);
                }
                clflush_host(self.moe_mega_hflag as *const u8, 4);
            } else {
                self.be
                    .copy_h2d_async(ws.cpu_partial, self.pinned_cpu_partial as *const u8, n * 4)
                    .map_err(|e| format!("copy cpu partial: {e}"))?;
            }
        }
        self.fm();
        self.bar()?;
        self.fm();
        if esimd_moe && !moe_mega {
            let wsel = |i: usize| -> f32 { if i < h { hit_weights[i] } else { 0.0 } };
            self.be
                .launch(
                    "hm_moe_combine_v2_args",
                    &[
                        KernelArg::Ptr(ws.block_out),
                        KernelArg::Ptr(ws.downs),
                        KernelArg::Ptr(ws.g_gate),
                        KernelArg::Ptr(ws.cpu_partial),
                        KernelArg::U32(n as u32),
                        KernelArg::U32(h as u32),
                        KernelArg::U32(use_cpu as u32),
                        KernelArg::F32(wsel(0)),
                        KernelArg::F32(wsel(1)),
                        KernelArg::F32(wsel(2)),
                        KernelArg::F32(wsel(3)),
                        KernelArg::F32(wsel(4)),
                        KernelArg::F32(wsel(5)),
                        KernelArg::F32(wsel(6)),
                        KernelArg::F32(wsel(7)),
                    ],
                    [wg(n), 1, 1],
                )
                .map_err(|e| format!("hm_moe_combine_v2_args: {e}"))?;
        } else if !moe_mega {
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
        }
        self.fm();
        self.bar()?;
        self.fm();
        Ok(())
    }

    /// Allocate the batched-prefill buffers (arena, staging mirrors, score
    /// and job buffers). They are loaded once and released after prefill when
    /// no MTP/DFlash drafter needs the arena for verify windows (P0-6).
    /// Build and upload the per-slot batch descriptors for the current
    /// `wsb_base` (`rows` slots). Descriptors embed absolute workspace
    /// pointers, so they must be rebuilt whenever the buffer set is
    /// reallocated. Returns the device bytes of the three descriptor arrays.
    fn rebuild_batch_descs(&self, rows: usize) -> Result<usize, String> {
        let cfg = &self.model.cfg;
        let ws_off = &self.ws_off;
        let wsb_base = self.wsb_base.get();
        let fld_base = |b: usize, off: usize| wsb_base + (b * ws_off.total + off) as u64 * 4;
        let mut total = 0usize;
        // PLE key/value descriptors: [slot][2]
        let mut ple_descs = Vec::with_capacity(2 * rows);
        match &self.ple {
            Some(p) => {
                for b in 0..rows {
                    ple_descs.push(desc_of(
                        &p.key,
                        fld_base(b, ws_off.ple_emb),
                        fld_base(b, ws_off.ple_key),
                        0,
                        0.0,
                        0,
                    ));
                    ple_descs.push(desc_of(
                        &p.value,
                        fld_base(b, ws_off.ple_emb),
                        fld_base(b, ws_off.ple_value),
                        0,
                        0.0,
                        0,
                    ));
                }
            }
            None => {
                for _ in 0..(2 * rows) {
                    ple_descs.push(BatchDesc::default());
                }
            }
        }
        self.prefill_ple_ok
            .set(ple_descs.iter().all(|d| d.n == 0 || esimd_batch_desc_ok(d)));
        self.prefill_ple_desc.set(upload_descs(&self.be, &ple_descs)?);
        total += ple_descs.len() * std::mem::size_of::<BatchDesc>();
        // Router descriptors: [layer][slot]
        let mut router_descs = Vec::with_capacity(cfg.n_layer * rows);
        for layer in 0..cfg.n_layer {
            for b in 0..rows {
                router_descs.push(desc_of(
                    &self.layers[layer].moe.router,
                    fld_base(b, ws_off.mixed),
                    fld_base(b, ws_off.router),
                    0,
                    0.0,
                    0,
                ));
            }
        }
        self.prefill_router_ok
            .set(router_descs.iter().all(esimd_batch_desc_ok));
        self.prefill_router_desc
            .set(upload_descs(&self.be, &router_descs)?);
        total += router_descs.len() * std::mem::size_of::<BatchDesc>();
        // QSA indexer q/k descriptors: [layer][slot][2]
        let mut qsa_descs = Vec::with_capacity(cfg.n_layer * 2 * rows);
        for layer in 0..cfg.n_layer {
            match self.layers[layer].attn {
                AttnW::Qsa { iq, ik, .. } => {
                    for b in 0..rows {
                        qsa_descs.push(desc_of(
                            &iq,
                            fld_base(b, ws_off.mixed),
                            fld_base(b, ws_off.qsa_iq),
                            0,
                            0.0,
                            0,
                        ));
                        qsa_descs.push(desc_of(
                            &ik,
                            fld_base(b, ws_off.mixed),
                            0,
                            0,
                            0.0,
                            0,
                        ));
                    }
                }
                _ => {
                    for _ in 0..(2 * rows) {
                        qsa_descs.push(BatchDesc::default());
                    }
                }
            }
        }
        self.prefill_qsa_ok
            .set(qsa_descs.iter().all(|d| d.n == 0 || esimd_batch_desc_ok(d)));
        self.prefill_qsa_desc.set(upload_descs(&self.be, &qsa_descs)?);
        total += qsa_descs.len() * std::mem::size_of::<BatchDesc>();
        self.desc_bytes.set(total);
        Ok(total)
    }

    /// Allocate the batch-sized buffer set for `rows` workspace rows.
    /// `tag` only labels allocation errors; `with_gg` includes the grouped
    /// BF16 GEMM scratch (only used for m >= 8, i.e. prefill chunks).
    /// Returns the device bytes allocated (pinned host bytes are not counted).
    fn alloc_buf_set(&self, rows: usize, tag: &str, with_gg: bool) -> Result<usize, String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let topk = cfg.n_expert_used;
        let n_exp = cfg.n_expert;
        let pb = rows;
        let dev_bytes = Cell::new(0usize);
        let dev = |bytes: usize, what: &str| -> Result<u64, String> {
            let p = self
                .be
                .alloc_device(bytes.max(1))
                .map_err(|e| format!("alloc {tag} {what}: {e}"))?;
            dev_bytes.set(dev_bytes.get() + bytes.max(1));
            Ok(p)
        };
        let pin = |bytes: usize, what: &str| -> Result<u64, String> {
            self.be
                .alloc_host_pinned(bytes.max(1))
                .map_err(|e| format!("alloc pinned {tag} {what}: {e}"))
        };
        self.wsb_base.set(dev(self.ws_off.total * pb * 4, "workspace")?);
        self.split_partial.set(dev(16 * pb * 256 * 4, "split partial")?);
        if with_gg {
            self.gg_scratch.set(dev(48 * 1024 * 1024, "gg scratch")?);
            self.gg_off_dev.set(dev(16, "gg offsets")?);
            self.gg_off_pinned.set(pin(16, "gg offsets pin")?);
        } else {
            self.gg_scratch.set(0);
            self.gg_off_dev.set(0);
            self.gg_off_pinned.set(0);
        }
        self.moe_w_dev.set(dev(pb * topk * 4, "moe routing weights")?);
        self.pinned_ple_mt.set(pin(pb * n * 4, "ple staging")?);
        self.pinned_router_mt.set(pin(pb * n_exp * 4, "router mt")?);
        self.router_mt_dev.set(dev(pb * n_exp * 4, "router mt dev")?);
        self.pinned_mixed_mt.set(pin(pb * n * 4, "mixed mt")?);
        self.pinned_bases_mt.set(pin(pb * topk * 8, "bases mt")?);
        self.pinned_weights_mt.set(pin(pb * topk * 4, "weights mt")?);
        self.pinned_partial_mt.set(pin(pb * n * 4, "partial mt")?);
        if self.qsa_width_cap > 0 {
            // Sparse-prefill indexer scores: sized for `qsa_score_sb` tokens
            // (32 MB cap) in the full set, capped at `rows` in the small set.
            let srows = self.qsa_score_sb.min(pb).max(1);
            let sb = srows * self.qsa_score_row * 4;
            let ids = pb * self.qsa_width_cap * 4;
            self.qsa_scores_mt.set(dev(sb, "qsa scores mt")?);
            self.qsa_ids_mt.set(dev(ids, "qsa ids mt")?);
            self.pinned_scores_mt.set(pin(sb, "qsa scores mt pin")?);
            self.pinned_ids_mt.set(pin(ids, "qsa ids mt pin")?);
        }
        // Descriptors embed absolute workspace pointers: rebuild them for this
        // allocation's wsb_base and slot count.
        let _desc = self.rebuild_batch_descs(pb)?;
        Ok(dev_bytes.get())
    }

    /// Release the 17 buffer cells of the current set. Returns (freed count,
    /// device bytes). Does not touch `reclaim_bytes`; callers decide whether
    /// the device bytes become expert-cache budget.
    fn free_buf_cells(&self) -> (usize, usize) {
        let cells = [
            &self.wsb_base,
            &self.split_partial,
            &self.gg_scratch,
            &self.gg_off_dev,
            &self.gg_off_pinned,
            &self.moe_w_dev,
            &self.pinned_ple_mt,
            &self.pinned_router_mt,
            &self.router_mt_dev,
            &self.pinned_mixed_mt,
            &self.pinned_bases_mt,
            &self.pinned_weights_mt,
            &self.pinned_partial_mt,
            &self.qsa_scores_mt,
            &self.qsa_ids_mt,
            &self.pinned_scores_mt,
            &self.pinned_ids_mt,
        ];
        let mut freed = 0usize;
        for c in cells {
            let v = c.replace(0);
            if v != 0 {
                let _ = self.be.free(v);
                freed += 1;
            }
        }
        for c in [&self.prefill_ple_desc, &self.prefill_router_desc, &self.prefill_qsa_desc] {
            let v = c.replace(0);
            if v != 0 {
                let _ = self.be.free(v);
                freed += 1;
            }
        }
        let dev = self.prefill_dev_bytes.replace(0) + self.desc_bytes.replace(0);
        self.buf_rows.set(0);
        (freed, dev)
    }

    fn prefill_bufs_alloc(&self, m: usize) -> Result<(), String> {
        // Size the buffer set for this chunk: power-of-two rows clamped to
        // [1024, prefill_batch]. Short prompts/suffixes get a 1024-row set
        // (~140 MiB arena) instead of the full 4096-row set (~553 MiB), so
        // only that much VRAM is taken from the expert cache during prefill.
        let cap = self.prefill_batch.max(VERIFY_BUF_ROWS);
        let mut need = m.max(1).next_power_of_two().min(cap).max(VERIFY_BUF_ROWS);
        if need > VERIFY_BUF_ROWS && need < 1024 && cap >= 1024 {
            need = 1024;
        }
        if self.wsb_base.get() != 0 {
            if self.buf_rows.get() >= need && self.buf_rows.get() > VERIFY_BUF_ROWS {
                return Ok(());
            }
            // A smaller (or verify) set is resident: release it first. Its
            // device bytes were already deducted from `reclaim_bytes`.
            let _ = self.be.sync_inner();
            let _ = self.free_buf_cells();
        }
        // Give back any expert cache slots grown into the post-prefill free
        // VRAM so the arena and streaming banks fit for another prefill; they
        // are grown again when this prefill releases its buffers.
        let grown = self.cache_grown_bytes.replace(0);
        if grown > 0 && self.cache_pool_start < self.cache_pool_end.get() {
            let _ = self.be.sync_inner();
            let _ = self.release_cache_pool_bytes(grown);
        }
        let pb = need;
        let t0 = std::time::Instant::now();
        let dev = self.alloc_buf_set(pb, "prefill", pb >= 128)?;
        self.gg_off_m.set(0);
        self.prefill_dev_bytes.set(dev);
        self.buf_rows.set(pb);
        if std::env::var_os("HAOMANA_PREFILL_MEM_PROF").is_some() {
            eprintln!(
                "[prefill-mem] allocated prefill buffers ({pb} rows) in {:.1} ms",
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// Small post-prefill buffer set for MTP/DFlash verify windows: 16 rows
    /// instead of `prefill_batch` (4096) rows, so the ~700 MiB prefill arena
    /// and companions become expert-cache slots for decode. Returns the device
    /// bytes allocated so the caller can keep them out of `reclaim_bytes`.
    fn verify_bufs_alloc(&self) -> Result<usize, String> {
        if self.wsb_base.get() != 0 {
            return Ok(0);
        }
        let rows = std::env::var("HAOMANA_VERIFY_BUF_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(1, PREFILL_MAX_BATCH))
            .unwrap_or(VERIFY_BUF_ROWS);
        let dev = self.alloc_buf_set(rows, "verify", false)?;
        self.buf_rows.set(rows);
        let total = dev + self.desc_bytes.get();
        if std::env::var_os("HAOMANA_PREFILL_MEM_PROF").is_some() {
            eprintln!("[prefill-mem] verify buffers: {rows} rows, {total} B device");
        }
        Ok(total)
    }

    /// Release the batched-prefill buffers (after prefill; kept when
    /// `HAOMANA_PREFILL_KEEP=1`). With a drafter loaded the caller follows up
    /// with `verify_bufs_alloc()` for the small verify set.
    fn prefill_bufs_free(&self) -> usize {
        if std::env::var("HAOMANA_PREFILL_KEEP").ok().as_deref() == Some("1") {
            return 0;
        }
        let (freed, dev) = self.free_buf_cells();
        if freed > 0 && std::env::var_os("HAOMANA_PREFILL_MEM_PROF").is_some() {
            eprintln!("[prefill-mem] released {freed} prefill buffers after prefill");
        }
        if freed > 0 {
            self.reclaim_bytes.set(self.reclaim_bytes.get() + dev);
        }
        dev
    }

    /// Grow the shared expert-cache pool by `add_slots` (multiple of
    /// CACHE_POOL_CHUNK) into freed VRAM; returns the slots actually added.
    fn grow_cache_pool_chunks(&self, add_slots: usize) -> Result<usize, String> {
        let chunk = CACHE_POOL_CHUNK;
        let n_chunks = add_slots / chunk;
        let sb = self.slot_bytes;
        if n_chunks == 0 || sb == 0 {
            return Ok(0);
        }
        let base = self.cache_pool_end.get();
        let old_len = base;
        let mut added = 0usize;
        {
            let mut chunks = self.dev_pool_chunks.borrow_mut();
            for _ in 0..n_chunks {
                match self.be.alloc_device(chunk * sb) {
                    Ok(p) => {
                        chunks.push(p);
                        added += chunk;
                    }
                    Err(_) => break,
                }
            }
        }
        if added == 0 {
            return Ok(0);
        }
        let new_end = base + added;
        let new_len = old_len.max(new_end);
        {
            let mut sk = self.cache_slot_key.borrow_mut();
            let mut rf = self.cache_ref.borrow_mut();
            let mut inf = self.cache_inflight.borrow_mut();
            let mut pv = self.cache_prev.borrow_mut();
            let mut nx = self.cache_next.borrow_mut();
            sk.resize(new_len, None);
            rf.resize(new_len, false);
            inf.resize(new_len, false);
            pv.resize(new_len, LRU_NIL);
            nx.resize(new_len, LRU_NIL);
            for slot in base..new_end {
                sk[slot] = None;
                rf[slot] = false;
                inf[slot] = false;
                pv[slot] = LRU_NIL;
                nx[slot] = LRU_NIL;
            }
        }
        self.cache_pool_end.set(new_end);
        self.cache_slots.set(new_len);
        Ok(added)
    }

    /// Post-prefill: move expert-cache slots into the VRAM freed by the
    /// streaming banks and prefill buffers. The decode footprint never exceeds
    /// the prefill peak because only bytes actually freed are reused.
    fn grow_cache_pool_from_reclaim(&self) {
        let budget = self.reclaim_bytes.replace(0);
        if !self.cache_lfu || self.slot_bytes == 0 {
            return;
        }
        if std::env::var("HAOMANA_CACHE_GROW").ok().as_deref() == Some("0") {
            return;
        }
        // Keep 128 MiB of headroom: filling the freed prefill footprint to the
        // last slot pushed the process to ~7.8 GiB on the 9.7 GiB card, which
        // produced GPU engine timeouts (LiveKernelEvent 0x141) and one hard
        // system freeze during testing. 128 MiB slack keeps decode ~7.2 GiB.
        let reserve = 128usize * 1024 * 1024;
        if budget <= reserve + self.slot_bytes * CACHE_POOL_CHUNK {
            return;
        }
        let n_slots = ((budget - reserve) / self.slot_bytes) / CACHE_POOL_CHUNK
            * CACHE_POOL_CHUNK;
        if n_slots == 0 {
            return;
        }
        let t = Instant::now();
        if let Ok(added) = self.grow_cache_pool_chunks(n_slots) {
            if added > 0 {
                self.cache_grown_bytes
                    .set(self.cache_grown_bytes.get() + added * self.slot_bytes);
                eprintln!(
                    "[gpu] expert cache grown +{added} slots ({:.1} MiB) into freed prefill VRAM in {:.1} ms; slots {} pool_end {}",
                    (added * self.slot_bytes) as f64 / 1048576.0,
                    t.elapsed().as_secs_f64() * 1e3,
                    self.cache_slots.get(),
                    self.cache_pool_end.get()
                );
            }
        }
    }

    /// Whether the GPU-only streaming MoE path applies to a chunk/layer.
    /// Allocate the streaming MoE banks on first use (large prefill chunks).
    /// Safe no-op when already allocated or when streaming is not configured.
    fn stream_alloc(&self) -> Result<(), String> {
        if self.stream_layer_bytes == 0
            || self.stream_vram.get() != 0
            || self.stream_pinned.get() != 0
        {
            return Ok(());
        }
        let bytes = 2 * self.stream_layer_bytes;
        let v = self
            .be
            .alloc_device(bytes)
            .map_err(|e| format!("alloc stream vram ({bytes} B): {e}"))?;
        let h = match self.be.alloc_host_pinned(bytes) {
            Ok(h) => h,
            Err(e) => {
                let _ = self.be.free(v);
                return Err(format!("alloc stream pinned ({bytes} B): {e}"));
            }
        };
        self.stream_vram.set(v);
        self.stream_pinned.set(h);
        if std::env::var_os("HAOMANA_STREAM_PROF").is_some() {
            eprintln!("[stream-prof] stream_alloc {} MiB vram + pinned", bytes / 1048576);
        }
        Ok(())
    }

    /// Release the streaming MoE banks (after prefill; no worker may still
    /// reference them).
    fn stream_free(&self) {
        let v = self.stream_vram.replace(0);
        let h = self.stream_pinned.replace(0);
        if v != 0 {
            if self.be.free(v).is_ok() {
                self.reclaim_bytes
                    .set(self.reclaim_bytes.get() + 2 * self.stream_layer_bytes);
            }
        }
        if h != 0 {
            let _ = self.be.free(h);
        }
        *self.stream_job.borrow_mut() = None;
        *self.spec_job.borrow_mut() = None;
        *self.stream_res_slots.borrow_mut() = Vec::new();
        *self.stream_bank_slot.borrow_mut() = Vec::new();
        *self.stream_copy_ids.borrow_mut() = Vec::new();
        self.stream_bank_count.set(0);
        self.spec_layer.set(usize::MAX);
        self.spec_dma_layer.set(usize::MAX);
        self.bank_spec_layer.set(usize::MAX);
    }

    fn stream_eligible(&self, layer: usize, m: usize) -> bool {
        let cfg = &self.model.cfg;
        let info = &self.expert_info[layer];
        !self.quiet.get()
            && m >= 128
            && std::env::var_os("HAOMANA_XMX_SLM").map_or(true, |v| v != "0")
            && std::env::var_os("HAOMANA_XMX_STREAM").map_or(true, |v| v != "0")
            && cfg.moe_intermediate_size == 512
            && info.ff == cfg.moe_intermediate_size
            && info.hidden == cfg.hidden_size
            && info.gate_ty == 23
            && info.up_ty == 23
            && info.down_ty == 12
            && info.gate_rb == info.up_rb
            && info.gate_bytes == info.up_bytes
            && cfg.hidden_size % 512 == 0
            && self.stream_vram.get() != 0
            && self.stream_pinned.get() != 0
    }

    /// Stage all routed experts of `layer` into the layer buffer (layout:
    /// all gate experts, all up experts, all down experts), pipelining host
    /// memcpy from the mmap slices with copy-engine DMA in 32-expert chunks.
    /// Runs on a background worker so the main thread can keep queueing the
    /// next layer's dense kernels and MoE while the copy engine works; the
    /// MoE helper joins the worker and waits for the DMA before launching.
    /// Routed-only streaming for short prompt chunks: the layer's routing is
    /// known on the host before its MoE runs, so only the experts the prompt
    /// actually routed (and that are not already resident in the expert cache)
    /// are copied into the stream bank instead of all 256 experts.
    fn stream_routed_mode(&self, m: usize) -> bool {
        match std::env::var("HAOMANA_STREAM_ROUTED").ok().as_deref() {
            Some("0") | Some("false") | Some("off") => false,
            Some(_) => true,
            None => m < 1024,
        }
    }

    /// Speculative next-layer staging config: HAOMANA_STREAM_SPEC=<mode>:<cap>
    /// mode 0 off, 1 = previous-layer routed set topped up from the hot order
    /// table, 2 = hot order table only.
    fn stream_spec_mode(&self) -> (u8, usize) {
        if let Ok(v) = std::env::var("HAOMANA_STREAM_SPEC") {
            let mut it = v.split(':');
            let mode = it.next().and_then(|x| x.parse::<u8>().ok()).unwrap_or(0);
            let cap = it.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(96);
            return (mode, cap);
        }
        (0, 0)
    }

    /// Start the background host copy of predicted experts for `layer` into
    /// the pinned bank of parity (layer & 1). Only the host copy is done by
    /// the worker; the copy-engine DMA is issued later by `stream_spec_dma`.
    fn stream_spec_start(&self, layer: usize, m: usize) -> Result<(), String> {
        let (mode, cap) = self.stream_spec_mode();
        if mode == 0 || cap == 0 || !self.stream_eligible(layer, m) || m >= 1024 || layer == 0 {
            return Ok(());
        }
        self.stream_spec_join_any()?;
        let cfg = &self.model.cfg;
        let n_exp = cfg.n_expert;
        let hot: &[u8] = include_bytes!("../data/hot_experts_40x256.bin");
        let mut order: Vec<usize> = Vec::with_capacity(n_exp);
        if hot.len() >= 8 && &hot[0..4] == b"HMHP" {
            for i in 0..((hot.len() - 8) / 2).min(cfg.n_layer * n_exp) {
                let code = u16::from_le_bytes([hot[8 + 2 * i], hot[9 + 2 * i]]) as usize;
                if code >> 8 == layer {
                    order.push(code & 0xff);
                }
            }
        }
        let cap = cap.min(224);
        let mut ids: Vec<usize> = Vec::new();
        let mut seen = vec![false; n_exp];
        {
            let map = self.cache_map.borrow();
            let inflight = self.cache_inflight.borrow();
            let resident = |e: usize| -> bool {
                let key = ((layer as u32) << 8) | e as u32;
                map.get(&key)
                    .copied()
                    .map_or(false, |s| s < inflight.len() && !inflight[s])
            };
            let prev = self.prev_layer_routed.borrow();
            if mode == 1 {
                for &e in prev.iter() {
                    if ids.len() >= cap {
                        break;
                    }
                    if e < n_exp && !seen[e] && !resident(e) {
                        seen[e] = true;
                        ids.push(e);
                    }
                }
            }
            for &e in order.iter() {
                if ids.len() >= cap {
                    break;
                }
                if e < n_exp && !seen[e] && !resident(e) {
                    seen[e] = true;
                    ids.push(e);
                }
            }
        }
        let k = ids.len();
        *self.spec_ids.borrow_mut() = ids.clone();
        self.spec_layer.set(usize::MAX);
        self.spec_dma_layer.set(usize::MAX);
        if k == 0 {
            self.spec_layer.set(layer);
            return Ok(());
        }
        let info = &self.expert_info[layer];
        let gb = info.gate_bytes;
        let ub = info.up_bytes;
        let db = info.down_bytes;
        let n_exp = cfg.n_expert;
        let up_off = n_exp * gb;
        let dn_off = n_exp * (gb + ub);
        let parity = layer & 1;
        let pin_base = self.stream_pinned.get() + (parity * self.stream_layer_bytes) as u64;
        let gate_p = info.gate_addr;
        let up_p = info.up_addr;
        let down_p = info.down_addr;
        let ids_c = ids;
        let h = std::thread::Builder::new()
            .name(format!("stream-spec-L{layer}"))
            .spawn(move || -> Result<(), String> {
                use rayon::prelude::*;
                let mut gu_tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(k * 2);
                let mut dn_tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(k);
                for (j, &e) in ids_c.iter().enumerate() {
                    gu_tasks.push((gate_p + e * gb, (pin_base + (j * gb) as u64) as usize, gb));
                    gu_tasks.push((up_p + e * ub, (pin_base + (up_off + j * ub) as u64) as usize, ub));
                    dn_tasks.push((down_p + e * db, (pin_base + (dn_off + j * db) as u64) as usize, db));
                }
                wide_pool().install(|| gu_tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                    std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                }));
                wide_pool().install(|| dn_tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                    std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                }));
                Ok(())
            })
            .map_err(|e| format!("stream spec spawn: {e}"))?;
        *self.spec_job.borrow_mut() = Some((layer, h));
        Ok(())
    }

    /// Join any running spec worker and record its layer as ready.
    fn stream_spec_join_any(&self) -> Result<(), String> {
        let job = self.spec_job.borrow_mut().take();
        if let Some((l, h)) = job {
            match h.join() {
                Ok(r) => r?,
                Err(_) => return Err("stream spec worker panicked".into()),
            }
            self.spec_layer.set(l);
        }
        Ok(())
    }

    /// If `layer`'s spec worker is still running, join it and mark ready.
    fn stream_spec_wait(&self, layer: usize) -> Result<(), String> {
        let is_target = self.spec_job.borrow().as_ref().map_or(false, |(l, _)| *l == layer);
        if is_target {
            let job = self.spec_job.borrow_mut().take();
            if let Some((l, h)) = job {
                match h.join() {
                    Ok(r) => r?,
                    Err(_) => return Err("stream spec worker panicked".into()),
                }
                self.spec_layer.set(l);
            }
        }
        Ok(())
    }

    /// Join the spec host copy for `layer` (if it targets it) and issue its
    /// copy-engine DMA; the DMA overlaps the layer's dense/attention kernels
    /// on the compute queue. Does not wait for the DMA.
    fn stream_spec_prepare(&self, layer: usize) -> Result<(), String> {
        let is_target = self.spec_job.borrow().as_ref().map_or(false, |(l, _)| *l == layer);
        if is_target {
            self.stream_spec_wait(layer)?;
        }
        if self.spec_layer.get() == layer {
            let ids = self.spec_ids.borrow().clone();
            let k = ids.len();
            *self.bank_spec_ids.borrow_mut() = ids;
            self.bank_spec_layer.set(layer);
            if k > 0 && !self.spec_dma_pending(layer) {
                self.stream_spec_dma(layer, k)?;
                self.spec_dma_layer.set(layer);
            }
        } else {
            self.bank_spec_ids.borrow_mut().clear();
            self.bank_spec_layer.set(usize::MAX);
        }
        Ok(())
    }

    fn spec_dma_pending(&self, layer: usize) -> bool {
        self.spec_dma_layer.get() == layer
    }

    /// Issue the copy-engine DMA of the spec-staged pinned bank for `layer`.
    fn stream_spec_dma(&self, layer: usize, k: usize) -> Result<(), String> {
        let info = &self.expert_info[layer];
        let gb = info.gate_bytes;
        let ub = info.up_bytes;
        let db = info.down_bytes;
        let n_exp = self.model.cfg.n_expert;
        let up_off = n_exp * gb;
        let dn_off = n_exp * (gb + ub);
        let parity = layer & 1;
        let pin_base = self.stream_pinned.get() + (parity * self.stream_layer_bytes) as u64;
        let vram_base = self.stream_vram.get() + (parity * self.stream_layer_bytes) as u64;
        self.be
            .copy_h2d_async_copyq(vram_base, pin_base as *const u8, up_off)
            .map_err(|e| format!("stream spec dma gate L{layer}: {e}"))?;
        self.be
            .copy_h2d_async_copyq(
                vram_base + up_off as u64,
                (pin_base + up_off as u64) as *const u8,
                up_off,
            )
            .map_err(|e| format!("stream spec dma up L{layer}: {e}"))?;
        self.be
            .copy_h2d_async_copyq(
                vram_base + dn_off as u64,
                (pin_base + dn_off as u64) as *const u8,
                k * db,
            )
            .map_err(|e| format!("stream spec dma down L{layer}: {e}"))?;
        Ok(())
    }

    /// Build the per-expert stream-bank mapping for `layer` from the expert
    /// cache contents and an optional routed-expert list. Resident experts
    /// keep their cache slot (`stream_res_slots`); the others are assigned
    /// compacted bank indices (`stream_bank_slot`) and listed in
    /// `stream_copy_ids`. Returns the number of experts to copy.
    fn stream_select_bank(&self, layer: usize, routed: Option<&[usize]>) -> usize {
        let cfg = &self.model.cfg;
        let n_exp = cfg.n_expert;
        let map = self.cache_map.borrow();
        let inflight = self.cache_inflight.borrow();
        let mut res = vec![usize::MAX; n_exp];
        let mut bank = vec![u32::MAX; n_exp];
        let mut copy = Vec::new();
        // Speculatively staged bank for this layer: its experts sit in the
        // layer bank at indices 0..spec_k (in spec order). Routed experts
        // outside the spec set are appended after spec_k and copied now.
        if let Some(ids) = routed {
            if self.bank_spec_layer.get() == layer {
                let sids = self.bank_spec_ids.borrow().clone();
                for (j, &e) in sids.iter().enumerate() {
                    if e >= n_exp {
                        continue;
                    }
                    let key = ((layer as u32) << 8) | e as u32;
                    let hit = map
                        .get(&key)
                        .copied()
                        .filter(|&s| s < inflight.len() && !inflight[s]);
                    if let Some(s) = hit {
                        res[e] = s;
                    } else {
                        bank[e] = j as u32;
                    }
                }
                let base_k = sids.len();
                let mut extra: Vec<usize> = Vec::new();
                for &e in ids {
                    if e >= n_exp || bank[e] != u32::MAX || res[e] != usize::MAX {
                        continue;
                    }
                    let key = ((layer as u32) << 8) | e as u32;
                    let hit = map
                        .get(&key)
                        .copied()
                        .filter(|&s| s < inflight.len() && !inflight[s]);
                    if let Some(s) = hit {
                        res[e] = s;
                    } else {
                        bank[e] = (base_k + extra.len()) as u32;
                        extra.push(e);
                    }
                }
                let k = base_k + extra.len();
                self.stream_bank_gen.set(self.pool_shrink_gen.get());
                *self.stream_res_slots.borrow_mut() = res;
                *self.stream_bank_slot.borrow_mut() = bank;
                *self.stream_copy_ids.borrow_mut() = extra;
                self.stream_bank_count.set(k);
                return k;
            }
        }
        let mut push_copy = |e: usize, bank: &mut Vec<u32>, copy: &mut Vec<usize>| {
            let key = ((layer as u32) << 8) | e as u32;
            let hit = map
                .get(&key)
                .copied()
                .filter(|&s| s < inflight.len() && !inflight[s]);
            if let Some(s) = hit {
                res[e] = s;
            } else {
                bank[e] = copy.len() as u32;
                copy.push(e);
            }
        };
        match routed {
            Some(ids) => {
                for &e in ids {
                    if e < n_exp {
                        push_copy(e, &mut bank, &mut copy);
                    }
                }
            }
            None => {
                for e in 0..n_exp {
                    push_copy(e, &mut bank, &mut copy);
                }
            }
        }
        let k = copy.len();
        self.stream_bank_gen.set(self.pool_shrink_gen.get());
        *self.stream_res_slots.borrow_mut() = res;
        *self.stream_bank_slot.borrow_mut() = bank;
        *self.stream_copy_ids.borrow_mut() = copy;
        self.stream_bank_count.set(k);
        k
    }

    /// Spawn a background worker that copies the selected bank experts'
    /// weights from the mmap into the pinned bank and issues the copy-engine
    /// DMA into the VRAM bank. `phase`: 0 = gate+up+down, 1 = gate+up,
    /// 2 = down. The caller joins the handle and `copyq_sync()`s before the
    /// weights are consumed.
    fn stream_copy_phase(
        &self,
        layer: usize,
        phase: u32,
    ) -> Result<std::thread::JoinHandle<Result<(), String>>, String> {
        let info = &self.expert_info[layer];
        let gb = info.gate_bytes;
        let ub = info.up_bytes;
        let db = info.down_bytes;
        let ids = self.stream_copy_ids.borrow().clone();
        let k = ids.len();
        let gate_p = info.gate_addr;
        let up_p = info.up_addr;
        let down_p = info.down_addr;
        let n_exp = self.model.cfg.n_expert;
        let up_off = n_exp * gb;
        let dn_off = n_exp * (gb + ub);
        let parity = layer & 1;
        let pin_base = self.stream_pinned.get() + (parity * self.stream_layer_bytes) as u64;
        let vram_base = self.stream_vram.get() + (parity * self.stream_layer_bytes) as u64;
        let do_gu = phase == 0 || phase == 1;
        let do_dn = phase == 0 || phase == 2;
        const CHUNK_E: usize = 32;
        // L0Backend is Sync; the worker only uses the copy queue while the
        // main thread is blocked joining it (or running compute-queue work).
        struct SendBe(usize);
        unsafe impl Send for SendBe {}
        let sbe = SendBe(self.be.as_ref() as *const L0Backend as usize);
        std::thread::Builder::new()
            .name(format!("stream-prefetch-L{layer}-p{phase}"))
            .spawn(move || -> Result<(), String> {
                let be = unsafe { &*(sbe.0 as *const L0Backend) };
                let chunks: Vec<(usize, usize)> = (0..k)
                    .step_by(CHUNK_E)
                    .map(|j0| (j0, (j0 + CHUNK_E).min(k)))
                    .collect();
                let ready = std::sync::atomic::AtomicUsize::new(0);
                std::thread::scope(|sc| -> Result<(), String> {
                    let chunks_ref = &chunks;
                    let ids_ref = &ids;
                    let ready_ref = &ready;
                    let tcopy = std::time::Instant::now();
                    sc.spawn(move || {
                        use rayon::prelude::*;
                        for (ci, &(j0, j1)) in chunks_ref.iter().enumerate() {
                            let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
                            for j in j0..j1 {
                                let e = ids_ref[j];
                                if do_gu {
                                    tasks.push((
                                        gate_p + e * gb,
                                        (pin_base + (j * gb) as u64) as usize,
                                        gb,
                                    ));
                                    tasks.push((
                                        up_p + e * ub,
                                        (pin_base + (up_off + j * ub) as u64) as usize,
                                        ub,
                                    ));
                                }
                                if do_dn {
                                    tasks.push((
                                        down_p + e * db,
                                        (pin_base + (dn_off + j * db) as u64) as usize,
                                        db,
                                    ));
                                }
                            }
                            tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                                std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                            });
                            ready_ref.store(ci + 1, std::sync::atomic::Ordering::Release);
                        }
                        if std::env::var_os("HAOMANA_STREAM_PROF").is_some() {
                            eprintln!("[stream-prof] L{layer} p{phase} hostcopy={:.2}ms k={k}", tcopy.elapsed().as_secs_f64() * 1e3);
                        }
                    });
                    for (ci, &(j0, j1)) in chunks.iter().enumerate() {
                        while ready.load(std::sync::atomic::Ordering::Acquire) <= ci {
                            std::hint::spin_loop();
                        }
                        let ng = j1 - j0;
                        if do_gu {
                            be.copy_h2d_async_copyq(
                                vram_base + (j0 * gb) as u64,
                                (pin_base + (j0 * gb) as u64) as *const u8,
                                ng * gb,
                            )
                            .map_err(|err| format!("stream h2d gate L{layer}: {err}"))?;
                            be.copy_h2d_async_copyq(
                                vram_base + (up_off + j0 * ub) as u64,
                                (pin_base + (up_off + j0 * ub) as u64) as *const u8,
                                ng * ub,
                            )
                            .map_err(|err| format!("stream h2d up L{layer}: {err}"))?;
                        }
                        if do_dn {
                            be.copy_h2d_async_copyq(
                                vram_base + (dn_off + j0 * db) as u64,
                                (pin_base + (dn_off + j0 * db) as u64) as *const u8,
                                ng * db,
                            )
                            .map_err(|err| format!("stream h2d down L{layer}: {err}"))?;
                        }
                    }
                    Ok(())
                })
            })
            .map_err(|e| format!("stream prefetch spawn: {e}"))
    }

    /// Start a background host-copy worker that stages the bank experts from
    /// the mmap into the pinned bank in chunks of `chunk_e` experts. `ready`
    /// counts the chunks fully copied so far, so the caller can issue DMA and
    /// launch compute per chunk while the worker keeps copying ahead.
    /// `phase`: 0 = gate+up+down, 1 = gate+up, 2 = down.
    fn stream_host_copy_start(
        &self,
        layer: usize,
        phase: u32,
        chunk_e: usize,
    ) -> Result<
        (
            std::sync::Arc<std::sync::atomic::AtomicUsize>,
            std::thread::JoinHandle<Result<(), String>>,
        ),
        String,
    > {
        let (gu, _dn, h) = self.stream_host_copy_start_2(layer, phase, phase, chunk_e)?;
        Ok((gu, h))
    }

    /// One worker copies the guard/up chunks (signalling `gu_ready` after each)
    /// and then the down chunks (signalling `dn_ready` after each), so the down
    /// copy overlaps the gate/up kernel tail and the activation kernel.
    fn stream_host_copy_start_2(
        &self,
        layer: usize,
        phase_gu: u32,
        phase_dn: u32,
        chunk_e: usize,
    ) -> Result<
        (
            std::sync::Arc<std::sync::atomic::AtomicUsize>,
            std::sync::Arc<std::sync::atomic::AtomicUsize>,
            std::thread::JoinHandle<Result<(), String>>,
        ),
        String,
    > {
        let info = &self.expert_info[layer];
        let gb = info.gate_bytes;
        let ub = info.up_bytes;
        let db = info.down_bytes;
        let ids = self.stream_copy_ids.borrow().clone();
        let k = ids.len();
        let gate_p = info.gate_addr;
        let up_p = info.up_addr;
        let down_p = info.down_addr;
        let n_exp = self.model.cfg.n_expert;
        let up_off = n_exp * gb;
        let dn_off = n_exp * (gb + ub);
        let parity = layer & 1;
        let pin_base = self.stream_pinned.get() + (parity * self.stream_layer_bytes) as u64;
        let do_gu = phase_gu == 0 || phase_gu == 1;
        let do_dn = phase_dn == 0 || phase_dn == 2;
        let ready = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ready_dn = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ready_c = ready.clone();
        let ready_dn_c = ready_dn.clone();
        let step = chunk_e.max(1);
        let h = std::thread::Builder::new()
            .name(format!("stream-hostcopy-L{layer}-p{phase_gu}"))
            .spawn(move || -> Result<(), String> {
                use rayon::prelude::*;
                let chunks: Vec<(usize, usize)> = (0..k)
                    .step_by(step)
                    .map(|j0| (j0, (j0 + step).min(k)))
                    .collect();
                for (ci, &(j0, j1)) in chunks.iter().enumerate() {
                    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
                    if do_gu {
                        for j in j0..j1 {
                            let e = ids[j];
                            tasks.push((
                                gate_p + e * gb,
                                (pin_base + (j * gb) as u64) as usize,
                                gb,
                            ));
                            tasks.push((
                                up_p + e * ub,
                                (pin_base + (up_off + j * ub) as u64) as usize,
                                ub,
                            ));
                        }
                    }
                    wide_pool().install(|| tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                        std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                    }));
                    ready_c.store(ci + 1, std::sync::atomic::Ordering::Release);
                }
                if do_dn {
                    for (ci, &(j0, j1)) in chunks.iter().enumerate() {
                        let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
                        for j in j0..j1 {
                            let e = ids[j];
                            tasks.push((
                                down_p + e * db,
                                (pin_base + (dn_off + j * db) as u64) as usize,
                                db,
                            ));
                        }
                        wide_pool().install(|| tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                            std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                        }));
                        ready_dn_c.store(ci + 1, std::sync::atomic::Ordering::Release);
                    }
                }
                Ok(())
            })
            .map_err(|e| format!("stream host copy spawn: {e}"))?;
        Ok((ready, ready_dn, h))
    }

    /// Eager full-layer prefetch: stage all non-resident experts of `layer`
    /// in the background while the main thread queues the layer's dense and
    /// attention kernels (large prefill chunks where most experts are routed).
    fn stream_prefetch_start(&self, layer: usize) -> Result<(), String> {
        self.stream_prefetch_wait()?;
        let k = self.stream_select_bank(layer, None);
        if k == 0 {
            return Ok(());
        }
        let handle = self.stream_copy_phase(layer, 0)?;
        *self.stream_job.borrow_mut() = Some((layer, handle));
        Ok(())
    }

    /// Wait for a spawned copy-phase worker (if any) and its copy-engine DMA.
    fn stream_prefetch_wait(&self) -> Result<(), String> {
        let t0 = Instant::now();
        let job = self.stream_job.borrow_mut().take();
        let mut tjoin = 0.0f64;
        let mut has = false;
        let mut wait_layer = 0usize;
        if let Some((_layer, h)) = job {
            has = true;
            wait_layer = _layer;
            let tj = Instant::now();
            match h.join() {
                Ok(r) => r?,
                Err(_) => return Err("stream prefetch worker panicked".into()),
            }
            tjoin = tj.elapsed().as_secs_f64() * 1e3;
        }
        let ts = Instant::now();
        self.be.copyq_sync().map_err(|e| e.to_string())?;
        if has && std::env::var_os("HAOMANA_STREAM_PROF").is_some() {
            eprintln!(
                "[stream-wait] layer={} join={:.2}ms copyq={:.2}ms total={:.2}ms",
                wait_layer,
                tjoin,
                ts.elapsed().as_secs_f64() * 1e3,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// GPU-only streaming MoE for large prefill chunks: expert weights were
    /// prefetched into the layer buffer (or are resident in the cache) by
    /// `stream_prefetch_layer`; build expert-major 16-token jobs and run the
    /// xmx grouped gate/up, activation, down and combine in one GPU queue
    /// chain with no CPU misses and no cache admission.
    fn moe_layer_stream_mt(
        &self,
        layer: usize,
        wsbs: &[Ws],
        sels: &[Vec<usize>],
        wvecs: &[Vec<f32>],
        prompt_fill: bool,
        routed_copy: bool,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;
        let topk = cfg.n_expert_used;
        let n_exp = cfg.n_expert;
        let lw = &self.layers[layer];
        let mw = lw.moe;
        let info = &self.expert_info[layer];
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let prof = std::env::var_os("HAOMANA_MOE_PROF").is_some();
        let tphase = Instant::now();
        let max_uses = self.prefill_batch * topk;
        let job_slots = 16usize;
        let ptr_entries = max_uses * job_slots;
        let ptr_bytes = ptr_entries * 8;
        let base_off = 5 * ptr_bytes;
        let meta_off = base_off + max_uses * 8;
        let gate_bytes = info.gate_bytes;
        let up_bytes = info.up_bytes;
        let gu_bytes = gate_bytes + up_bytes;
        let dn_bytes = info.down_bytes;
        let k_bank = self.stream_bank_count.get();
        let vram_gu = self.stream_vram.get() + ((layer & 1) * self.stream_layer_bytes) as u64;
        let vram_up = vram_gu + (n_exp * gate_bytes) as u64;
        let vram_dn = vram_up + (n_exp * up_bytes) as u64;
        let spec_k = if routed_copy && self.bank_spec_layer.get() == layer {
            self.bank_spec_ids.borrow().len()
        } else {
            0
        };
        let res_slots = self.stream_res_slots.borrow().clone();
        let bank_slots = self.stream_bank_slot.borrow().clone();

        // 1. compact routing weights + job tables for every active expert
        unsafe {
            let pw = self.pinned_weights_mt.get() as *mut f32;
            for b in 0..m {
                for (i, &w) in wvecs[b].iter().enumerate() {
                    *pw.add(b * topk + i) = w;
                }
            }
        }
        self.be
            .copy_h2d_async(
                self.moe_w_dev.get(),
                self.pinned_weights_mt.get() as *const u8,
                m * topk * 4,
            )
            .map_err(|e| format!("stream copy routing weights: {e}"))?;

        let mut by_exp: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_exp];
        for b in 0..m {
            for (i, &e) in sels[b].iter().enumerate() {
                by_exp[e].push((b, i));
            }
        }
        let parr = |a: usize| (self.moe_use_pinned + (a * ptr_bytes) as u64) as *mut u64;
        let base_a = (self.moe_use_pinned + base_off as u64) as *mut u64;
        let base_up = self.moe_up_pinned as *mut u64;
        let base_b = self.moe_base_b_pinned as *mut u64;
        let meta_ptr = (self.moe_use_pinned + meta_off as u64) as *mut u32;
        // Tiled kernels (xmx_moe_t{16..128}_{gu,down}): one job per expert
        // holding its rows in BM-row tiles, so each weight block is decoded
        // once per tile and the DPAS rows padded per tile stay small.
        // HAOMANA_MOE_TQ=0 keeps the 16-row jobs.
        let mut max_rows = 0usize;
        for e in 0..n_exp {
            let r = by_exp[e].len();
            if r > max_rows {
                max_rows = r;
            }
        }
        let bm = std::env::var("HAOMANA_MOE_TQ_BM")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&b| matches!(b, 16 | 32 | 64 | 128))
            .unwrap_or_else(|| moe_tq_pick_bm((0..n_exp).map(|e| by_exp[e].len())));
        let tq = max_rows > job_slots
            && !matches!(
                std::env::var("HAOMANA_MOE_TQ").as_deref(),
                Ok("0") | Ok("false")
            );
        // BK=32 tiled kernels (one staging barrier per 32 k instead of two):
        // ~12-15% faster than the BK=16 ones in moe_tq_bench;
        // `HAOMANA_MOE_TQ32=0` restores BK=16.
        let tq32 = std::env::var("HAOMANA_MOE_TQ32").ok().as_deref() != Some("0");
        // Adaptive per-expert tile class (P1-9 tail padding): small expert row
        // batches and <=64-row tails run on the matching 16/32/64-row kernel
        // instead of a padded 128-row tile. `HAOMANA_MOE_TAIL=0` or an explicit
        // HAOMANA_MOE_TQ_BM keeps the old single-BM behaviour.
        let bm_env = std::env::var("HAOMANA_MOE_TQ_BM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&b| matches!(b, 16 | 32 | 64 | 128));
        // Default off: the mixed 128+{16,32,64} tail jobs were measured
        // +0.30 s slower on f400 (extra launches + low-efficiency small tiles
        // outweigh the saved padded DPAS rows); `HAOMANA_MOE_TAIL=1` opts in.
        let tail_split = tq
            && bm_env.is_none()
            && std::env::var("HAOMANA_MOE_TAIL").ok().as_deref() == Some("1");
        let (gu_name_16, gu_name_32, gu_name_64, gu_name_128) = if tq32 {
            (
                "xmx_moe_t16_gu32",
                "xmx_moe_t32_gu32",
                "xmx_moe_t64_gu32",
                "xmx_moe_t128_gu32",
            )
        } else {
            (
                "xmx_moe_t16_gu",
                "xmx_moe_t32_gu",
                "xmx_moe_t64_gu",
                "xmx_moe_t128_gu",
            )
        };
        let (dn_name_16, dn_name_32, dn_name_64, dn_name_128) = if tq32 {
            (
                "xmx_moe_t16_down32",
                "xmx_moe_t32_down32",
                "xmx_moe_t64_down32",
                "xmx_moe_t128_down32",
            )
        } else {
            (
                "xmx_moe_t16_down",
                "xmx_moe_t32_down",
                "xmx_moe_t64_down",
                "xmx_moe_t128_down",
            )
        };
        let gu_names = [gu_name_16, gu_name_32, gu_name_64, gu_name_128];
        let dn_names = [dn_name_16, dn_name_32, dn_name_64, dn_name_128];
        // A tiled job lays its ceil(rows / BM) M tiles end to end in the
        // pointer tables; `job_m` then holds (rows, tile offset in rows) per
        // job. The 16-row jobs keep one 16-slot block per job and rows only.
        let mut grid_ms = [1usize; 4];
        let mut job_bm: Vec<u8> = Vec::with_capacity(n_exp * 2);
        let bm_cls = |b: usize| -> usize {
            match b {
                16 => 0,
                32 => 1,
                64 => 2,
                _ => 3,
            }
        };
        let mut job_idx = 0usize;
        let mut entry_off = 0usize;
        let mut push_job = |piece: &[(usize, usize)],
                            bm_job: usize,
                            nslots: usize,
                            ea: u64,
                            eup: u64,
                            eb: u64,
                            job_idx: &mut usize,
                            entry_off: &mut usize|
         -> Result<(), String> {
            let jidx = *job_idx;
            if jidx >= max_uses {
                return Err(format!("stream moe jobs > {max_uses}"));
            }
            if *entry_off + nslots > ptr_entries {
                return Err(format!("stream moe job table full ({ptr_entries} slots)"));
            }
            unsafe {
                if tq {
                    *meta_ptr.add(2 * jidx) = piece.len() as u32;
                    *meta_ptr.add(2 * jidx + 1) = *entry_off as u32;
                } else {
                    *meta_ptr.add(jidx) = piece.len() as u32;
                }
                *base_a.add(jidx) = ea;
                *base_up.add(jidx) = eup;
                *base_b.add(jidx) = eb;
            }
            for si in 0..nslots {
                let (b, i) = if si < piece.len() { piece[si] } else { piece[0] };
                let wsb = &wsbs[b];
                unsafe {
                    *parr(0).add(*entry_off + si) = wsb.mixed;
                    *parr(1).add(*entry_off + si) = wsb.gu + (i * ff) as u64 * 4;
                    *parr(2).add(*entry_off + si) = wsb.gu + ((topk + i) * ff) as u64 * 4;
                    *parr(3).add(*entry_off + si) = wsb.acts + (i * ff) as u64 * 4;
                    *parr(4).add(*entry_off + si) = wsb.downs + (i * n) as u64 * 4;
                }
            }
            *entry_off += nslots;
            if tq {
                let cls = bm_cls(bm_job);
                job_bm.push(cls as u8);
                let tiles = piece.len().div_ceil(bm_job).max(1);
                if tiles > grid_ms[cls] {
                    grid_ms[cls] = tiles;
                }
            }
            *job_idx = jidx + 1;
            Ok(())
        };
        // Expert job order: in routed-only mode the copied (bank) experts come
        // first in bank index order so each copy chunk maps to a contiguous
        // job range (chunked copy + launch pipeline); resident experts follow.
        let mut exp_order: Vec<usize> = Vec::with_capacity(n_exp);
        let n_bank_exps = if routed_copy {
            // Bank experts in bank-index order (spec-staged range first, then
            // the synchronously copied extras), followed by resident experts.
            let mut banked: Vec<(u32, usize)> = Vec::new();
            for e in 0..n_exp {
                if by_exp[e].is_empty() {
                    continue;
                }
                if res_slots.get(e).copied().unwrap_or(usize::MAX) == usize::MAX {
                    let b = bank_slots.get(e).copied().unwrap_or(u32::MAX);
                    if b != u32::MAX {
                        banked.push((b, e));
                    }
                }
            }
            banked.sort_unstable();
            for &(_, e) in banked.iter() {
                exp_order.push(e);
            }
            banked.len()
        } else {
            0
        };
        for e in 0..n_exp {
            if by_exp[e].is_empty() {
                continue;
            }
            if routed_copy {
                if res_slots.get(e).copied().unwrap_or(usize::MAX) != usize::MAX {
                    exp_order.push(e);
                }
            } else {
                exp_order.push(e);
            }
        }
        // bank_job[j] = jobs produced by the first j bank experts (len k+1).
        // Bank experts are ordered by bank index at exp_order[0..n_bank_exps].
        let mut bank_job: Vec<usize> = vec![0];
        // spec_jobs = jobs of the spec-staged prefix (spec_k experts).
        let mut spec_jobs = 0usize;
        for (pos, &e) in exp_order.iter().enumerate() {
            if pos == spec_k && spec_jobs == 0 && bank_job.len() > spec_k {
                spec_jobs = *bank_job.last().unwrap();
            }
            let rows = &by_exp[e];
            if rows.is_empty() {
                if routed_copy && pos < n_bank_exps {
                    bank_job.push(job_idx);
                }
                continue;
            }
            let (ea, eup, eb) = {
                let s = res_slots.get(e).copied().unwrap_or(usize::MAX);
                if s != usize::MAX {
                    let b = self.slot_addr(s);
                    (b, b + gate_bytes as u64, b + gu_bytes as u64)
                } else {
                    let j = bank_slots.get(e).copied().unwrap_or(u32::MAX) as usize;
                    (
                        vram_gu + (j * gate_bytes) as u64,
                        vram_up + (j * up_bytes) as u64,
                        vram_dn + (j * dn_bytes) as u64,
                    )
                }
            };
            if tq {
                if tail_split {
                    let r = rows.len();
                    let mut specs: Vec<(usize, usize, usize)> = Vec::new(); // (bm, start, count)
                    if r <= 128 {
                        let b = if r <= 16 {
                            16
                        } else if r <= 32 {
                            32
                        } else if r <= 64 {
                            64
                        } else {
                            128
                        };
                        specs.push((b, 0, r));
                    } else {
                        let full = (r / 128) * 128;
                        let tail = r - full;
                        if tail > 64 {
                            // 65..127 tail: a 128 tile is cheaper than two
                            // weight-decoding tiles; keep one job.
                            specs.push((128, 0, r));
                        } else {
                            specs.push((128, 0, full));
                            if tail > 0 {
                                let b = if tail <= 16 {
                                    16
                                } else if tail <= 32 {
                                    32
                                } else {
                                    64
                                };
                                specs.push((b, full, tail));
                            }
                        }
                    }
                    for (bj, st, cnt) in specs {
                        let piece = &rows[st..st + cnt];
                        let nslots = cnt.div_ceil(bj) * bj;
                        push_job(piece, bj, nslots, ea, eup, eb, &mut job_idx, &mut entry_off)?;
                    }
                } else {
                    let nslots = rows.len().div_ceil(bm) * bm;
                    push_job(rows, bm, nslots, ea, eup, eb, &mut job_idx, &mut entry_off)?;
                }
            } else {
                for piece in rows.chunks(job_slots) {
                    push_job(piece, 0, job_slots, ea, eup, eb, &mut job_idx, &mut entry_off)?;
                }
            }
            if routed_copy && pos < n_bank_exps {
                bank_job.push(job_idx);
            }
        }
        if spec_k > 0 && spec_jobs == 0 {
            spec_jobs = if bank_job.len() > spec_k { bank_job[spec_k] } else { 0 };
        }
        let n_jobs = job_idx;
        if n_jobs > 0 {
            let meta_bytes = if tq { 2 * n_jobs * 4 } else { n_jobs * 4 };
            for a in 0..5 {
                self.be
                    .copy_h2d_async(
                        self.moe_use_dev[a],
                        parr(a) as *const u8,
                        entry_off * 8,
                    )
                    .map_err(|e| format!("stream copy job ptrs {a}: {e}"))?;
            }
            self.be
                .copy_h2d_async(self.moe_use_dev[5], base_a as *const u8, n_jobs * 8)
                .map_err(|e| format!("stream copy baseA: {e}"))?;
            self.be
                .copy_h2d_async(self.moe_up_dev, base_up as *const u8, n_jobs * 8)
                .map_err(|e| format!("stream copy baseUp: {e}"))?;
            self.be
                .copy_h2d_async(self.moe_base_b_dev, base_b as *const u8, n_jobs * 8)
                .map_err(|e| format!("stream copy baseB: {e}"))?;
            self.be
                .copy_h2d_async(self.moe_use_dev[6], meta_ptr as *const u8, meta_bytes)
                .map_err(|e| format!("stream copy job m: {e}"))?;
        }
        self.pts(layer * PTS_PER_LAYER + 7);
        if prof {
            moe_prof(3, tphase.elapsed().as_nanos() as u64);
        }
        // Launch the gate/up kernel for a job sub-range [jl, jh).
        let launch_gu_range = |jl: usize, jh: usize| -> Result<(), String> {
            if jh <= jl {
                return Ok(());
            }
            let nj = jh - jl;
            if tq {
                // (M tile, 256-column tile, gate|up) per work-group; each
                // matrix is [ff][n]. Jobs in [jl, jh) are split into contiguous
                // runs of the same tile class (adaptive per-expert BM).
                let tiles = ff / 256;
                let mut r0 = jl;
                while r0 < jh {
                    let cls = if tail_split || bm_env.is_none() {
                        job_bm[r0] as usize
                    } else {
                        bm_cls(bm)
                    };
                    let mut r1 = r0 + 1;
                    while r1 < jh && job_bm[r1] as usize == cls {
                        r1 += 1;
                    }
                    let nrun = r1 - r0;
                    let gm = grid_ms[cls].max(1);
                    let name = gu_names[cls];
                    self.be
                        .launch_wg(
                            name,
                            &[
                                KernelArg::Ptr(self.moe_use_dev[0]),
                                KernelArg::Ptr(self.moe_use_dev[1]),
                                KernelArg::Ptr(self.moe_use_dev[2]),
                                KernelArg::Ptr(self.moe_use_dev[5] + (r0 * 8) as u64),
                                KernelArg::Ptr(self.moe_up_dev + (r0 * 8) as u64),
                                KernelArg::Ptr(self.moe_use_dev[6] + (r0 * 8) as u64),
                                KernelArg::I32(n as i32),
                                KernelArg::I32(tiles as i32),
                                KernelArg::I32(gm as i32),
                                KernelArg::I32(info.gate_rb as i32),
                                KernelArg::I32(1),
                            ],
                            [(nrun * gm * tiles * 2) as u32, 1, 1],
                            32,
                        )
                        .map_err(|e| format!("stream {name}: {e}"))?;
                    r0 = r1;
                }
            } else {
                self.be
                    .launch_wg(
                        "xmx_moe_gu",
                        &[
                            KernelArg::Ptr(self.moe_use_dev[0] + (jl * 16 * 8) as u64),
                            KernelArg::Ptr(self.moe_use_dev[1] + (jl * 16 * 8) as u64),
                            KernelArg::Ptr(self.moe_use_dev[2] + (jl * 16 * 8) as u64),
                            KernelArg::Ptr(self.moe_use_dev[5] + (jl * 8) as u64),
                            KernelArg::Ptr(self.moe_up_dev + (jl * 8) as u64),
                            KernelArg::Ptr(self.moe_use_dev[6] + (jl * 4) as u64),
                            KernelArg::I32(n as i32),
                            KernelArg::I32(2),
                            KernelArg::I32(0),
                            KernelArg::I32(info.gate_rb as i32),
                            KernelArg::I32(1),
                        ],
                        [(2 * nj) as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("stream xmx_moe_gu: {e}"))?;
            }
            Ok(())
        };
        // Wait for the prefetched weights. In routed-only mode the gate/up
        // weights were not staged ahead of the routing (which was unknown
        // then): pipeline them in chunks - the GPU computes the gate/up of
        // chunk c while the host thread copies chunk c+1 and the copy engine
        // DMAs the next one. A final background copy stages the down weights
        // (overlapping the gate/up tail) for the down kernel below.
        if routed_copy && spec_k > 0 {
            self.be.copyq_sync().map_err(|e| e.to_string())?;
            // Launch the spec-staged experts' gate/up first, then copy the
            // extras (routed but not predicted) while the GPU computes them.
            launch_gu_range(0, spec_jobs)?;
            if k_bank > spec_k {
                let t0 = Instant::now();
                let extra: Vec<usize> = self.stream_copy_ids.borrow().clone();
                let info2 = &self.expert_info[layer];
                let gb = info2.gate_bytes;
                let ub = info2.up_bytes;
                let db = info2.down_bytes;
                let up_off = n_exp * gb;
                let dn_off = n_exp * (gb + ub);
                let pin_base = self.stream_pinned.get() + ((layer & 1) * self.stream_layer_bytes) as u64;
                let vram_base = vram_gu;
                let gate_p = info2.gate_addr;
                let up_p = info2.up_addr;
                let down_p = info2.down_addr;
                let base_k = spec_k;
                use rayon::prelude::*;
                let mut gu_tasks = Vec::with_capacity(extra.len() * 2);
                let mut dn_tasks = Vec::with_capacity(extra.len());
                for (i, &e) in extra.iter().enumerate() {
                    let j = base_k + i;
                    gu_tasks.push((gate_p + e * gb, (pin_base + (j * gb) as u64) as usize, gb));
                    gu_tasks.push((up_p + e * ub, (pin_base + (up_off + j * ub) as u64) as usize, ub));
                    dn_tasks.push((down_p + e * db, (pin_base + (dn_off + j * db) as u64) as usize, db));
                }
                wide_pool().install(|| gu_tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                    std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                }));
                // queue gu DMAs behind the spec DMA on the copy queue
                let ng = extra.len();
                self.be
                    .copy_h2d_async_copyq(
                        vram_base + (base_k * gb) as u64,
                        (pin_base + (base_k * gb) as u64) as *const u8,
                        ng * gb,
                    )
                    .map_err(|e| format!("stream extra h2d gate L{layer}: {e}"))?;
                self.be
                    .copy_h2d_async_copyq(
                        vram_base + (up_off + base_k * ub) as u64,
                        (pin_base + (up_off + base_k * ub) as u64) as *const u8,
                        ng * ub,
                    )
                    .map_err(|e| format!("stream extra h2d up L{layer}: {e}"))?;
                wide_pool().install(|| dn_tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                    std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                }));
                self.be
                    .copy_h2d_async_copyq(
                        vram_base + (dn_off + base_k * db) as u64,
                        (pin_base + (dn_off + base_k * db) as u64) as *const u8,
                        ng * db,
                    )
                    .map_err(|e| format!("stream extra h2d down L{layer}: {e}"))?;
                self.be.copyq_sync().map_err(|e| e.to_string())?;
                if std::env::var_os("HAOMANA_STREAM_PROF").is_some() {
                    eprintln!(
                        "[stream-prof] L{layer} spec_k={spec_k} extra={ng} extra_sync={:.2}ms",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                launch_gu_range(spec_jobs, n_jobs)?;
            } else if std::env::var_os("HAOMANA_STREAM_PROF").is_some() {
                eprintln!("[stream-prof] L{layer} spec_k={spec_k} hit_all");
            }
        } else if routed_copy {
            if k_bank > 0 {
                const CHUNK_GU: usize = 16;
                let n_chunks = k_bank.div_ceil(CHUNK_GU);
                // One worker copies the gate/up chunks; the down chunks are
                // copied by a phase-2 worker spawned after the GU launches so
                // they overlap the GU tail and the activation kernel.
                let (ready, _ready_dn, hcopy) =
                    self.stream_host_copy_start_2(layer, 1, 1, CHUNK_GU)?;
                let pin_base = self.stream_pinned.get() + ((layer & 1) * self.stream_layer_bytes) as u64;
                let vram_base = vram_gu;
                let up_off = n_exp * gate_bytes;
                let dn_off = n_exp * (gate_bytes + up_bytes);
                let dn_vram = vram_gu + dn_off as u64;
                let dn_pin = pin_base + dn_off as u64;
                let mut dn_issued = 0usize;
                let t_wait0 = Instant::now();
                let mut t_wait = 0f64;
                let mut t_sync = 0f64;
                let mut t_launch = 0f64;
                for ci in 0..n_chunks {
                    let tw = Instant::now();
                    while ready.load(std::sync::atomic::Ordering::Acquire) <= ci {
                        std::hint::spin_loop();
                    }
                    t_wait += tw.elapsed().as_secs_f64() * 1e3;
                    let j0 = ci * CHUNK_GU;
                    let j1 = (j0 + CHUNK_GU).min(k_bank);
                    let ng = j1 - j0;
                    self.be
                        .copy_h2d_async_copyq(
                            vram_base + (j0 * gate_bytes) as u64,
                            (pin_base + (j0 * gate_bytes) as u64) as *const u8,
                            ng * gate_bytes,
                        )
                        .map_err(|e| format!("stream h2d gate L{layer}: {e}"))?;
                    self.be
                        .copy_h2d_async_copyq(
                            vram_base + (up_off + j0 * up_bytes) as u64,
                            (pin_base + (up_off + j0 * up_bytes) as u64) as *const u8,
                            ng * up_bytes,
                        )
                        .map_err(|e| format!("stream h2d up L{layer}: {e}"))?;
                    let ts = Instant::now();
                    self.be.copyq_sync().map_err(|e| e.to_string())?;
                    t_sync += ts.elapsed().as_secs_f64() * 1e3;
                    let tl = Instant::now();
                    launch_gu_range(bank_job[j0], bank_job[j1])?;
                    t_launch += tl.elapsed().as_secs_f64() * 1e3;
                }
                let tj = Instant::now();
                match hcopy.join() {
                    Ok(r) => r?,
                    Err(_) => return Err("stream gu copy worker panicked".into()),
                }
                t_wait += tj.elapsed().as_secs_f64() * 1e3;
                // resident experts read from their cache slots: launch now
                launch_gu_range(bank_job[k_bank], n_jobs)?;
                if std::env::var_os("HAOMANA_STREAM_PROF").is_some() {
                    eprintln!(
                        "[stream-prof] L{layer} routed k={k_bank} chunks={n_chunks} pipe={:.2}ms wait={:.1} sync={:.1} launch={:.1}",
                        t_wait0.elapsed().as_secs_f64() * 1e3, t_wait, t_sync, t_launch
                    );
                }
                let _ = (dn_off, dn_vram, dn_pin, dn_issued);
            } else {
                launch_gu_range(0, n_jobs)?;
            }
        } else {
            self.stream_prefetch_wait()
                .map_err(|e| format!("stream prefetch wait: {e}"))?;
        }
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 8);

        // 2. routed gate/up, activation + shared gate, routed down, shared
        // down, combine - all queued on the compute queue.
        if n_jobs > 0 && !routed_copy {
            launch_gu_range(0, n_jobs)?;
            self.bar()?;
        }
        if routed_copy && k_bank > 0 && spec_k == 0 {
            let h = self.stream_copy_phase(layer, 2)?;
            *self.stream_job.borrow_mut() = Some((layer, h));
        }
        self.pts(layer * PTS_PER_LAYER + 9);
        {
            let mp = self.moe_meta_pinned as *mut u32;
            unsafe {
                for b in 0..m {
                    *mp.add(b) = topk as u32;
                }
            }
            self.be
                .copy_h2d_async(self.moe_meta_dev, mp as *const u8, m * 4)
                .map_err(|e| format!("stream copy moe meta: {e}"))?;
            self.bar()?;
        }
        let sg_off = (2 * topk * ff) as u32;
        self.be
            .launch_wg(
                "hm_moe_act_uses_mt",
                &[
                    KernelArg::Ptr(wsbs[0].acts),
                    KernelArg::Ptr(wsbs[0].gu),
                    KernelArg::Ptr(wsbs[0].mixed),
                    KernelArg::Ptr(lw.gil),
                    KernelArg::Ptr(wsbs[0].g_gate),
                    KernelArg::Ptr(self.moe_meta_dev),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(ff as u32),
                    KernelArg::U32(topk as u32),
                    KernelArg::U32(stride as u32),
                    KernelArg::U32(sg_off),
                    KernelArg::U32((topk * ff) as u32),
                ],
                [(topk + 2) as u32, m as u32, 1],
                64,
            )
            .map_err(|e| format!("stream hm_moe_act_uses_mt: {e}"))?;
        self.bar()?;
        if routed_copy && k_bank > 0 && spec_k == 0 {
            self.stream_prefetch_wait()
                .map_err(|e| format!("stream down copy wait: {e}"))?;
        }
        self.pts(layer * PTS_PER_LAYER + 10);
        if n_jobs > 0 {
            if tq {
                // down is [n][ff]; same per-class run splitting as gate/up.
                let tiles = n / 256;
                let mut r0 = 0usize;
                while r0 < n_jobs {
                    let cls = if tail_split || bm_env.is_none() {
                        job_bm[r0] as usize
                    } else {
                        bm_cls(bm)
                    };
                    let mut r1 = r0 + 1;
                    while r1 < n_jobs && job_bm[r1] as usize == cls {
                        r1 += 1;
                    }
                    let nrun = r1 - r0;
                    let gm = grid_ms[cls].max(1);
                    let name = dn_names[cls];
                    self.be
                        .launch_wg(
                            name,
                            &[
                                KernelArg::Ptr(self.moe_use_dev[3]),
                                KernelArg::Ptr(self.moe_use_dev[4]),
                                KernelArg::Ptr(self.moe_use_dev[4]),
                                KernelArg::Ptr(self.moe_base_b_dev + (r0 * 8) as u64),
                                KernelArg::Ptr(self.moe_up_dev + (r0 * 8) as u64),
                                KernelArg::Ptr(self.moe_use_dev[6] + (r0 * 8) as u64),
                                KernelArg::I32(ff as i32),
                                KernelArg::I32(tiles as i32),
                                KernelArg::I32(gm as i32),
                                KernelArg::I32(info.down_rb as i32),
                                KernelArg::I32(0),
                            ],
                            [(nrun * gm * tiles) as u32, 1, 1],
                            32,
                        )
                        .map_err(|e| format!("stream {name}: {e}"))?;
                    r0 = r1;
                }
            } else {
                self.be
                    .launch_wg(
                        "xmx_moe_down",
                        &[
                            KernelArg::Ptr(self.moe_use_dev[3]),
                            KernelArg::Ptr(self.moe_use_dev[4]),
                            KernelArg::Ptr(self.moe_use_dev[4]),
                            KernelArg::Ptr(self.moe_base_b_dev),
                            KernelArg::Ptr(self.moe_use_dev[6]),
                            KernelArg::I32(ff as i32),
                            KernelArg::I32((n / 512) as i32),
                            KernelArg::I32(0),
                            KernelArg::I32(info.down_rb as i32),
                            KernelArg::I32(0),
                        ],
                        [((n / 512) * n_jobs) as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("stream xmx_moe_down: {e}"))?;
            }
        }
        self.pts(layer * PTS_PER_LAYER + 11);
        let y_sh = self.wsb_base.get() + (self.ws_off.downs + topk * n) as u64 * 4;
        let x_sh = self.wsb_base.get() + (self.ws_off.acts + topk * ff) as u64 * 4;
        self.launch_gemv_mt(mw.down.ty, y_sh, x_sh, &mw.down, 0, 0.0, m, stride, stride)?;
        self.be
            .launch_wg(
                "hm_moe_combine_uses_mt",
                &[
                    KernelArg::Ptr(wsbs[0].block_out),
                    KernelArg::Ptr(wsbs[0].downs),
                    KernelArg::Ptr(self.moe_w_dev.get()),
                    KernelArg::Ptr(wsbs[0].g_gate),
                    KernelArg::Ptr(wsbs[0].cpu_partial),
                    KernelArg::Ptr(self.moe_meta_dev),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(topk as u32),
                    KernelArg::U32(stride as u32),
                    KernelArg::U32(topk as u32),
                ],
                [n.div_ceil(256) as u32, m as u32, 1],
                256,
            )
            .map_err(|e| format!("stream hm_moe_combine_uses_mt: {e}"))?;
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 12);
        if prof {
            moe_prof(4, tphase.elapsed().as_nanos() as u64);
        }
        // Prompt-hot cache fill: the layer's experts are sitting in the stream
        // VRAM bank; copy the prompt's most-routed ones into the persistent
        // expert cache with device-to-device copies so decode starts with a
        // cache shaped by the prompt instead of the generic hot list.
        if prompt_fill
            && self.cache_pool_pct_enabled()
            && std::env::var("HAOMANA_PFILL_NO_FILL").ok().as_deref() != Some("1")
        {
            self.prompt_fill_layer_cache(layer, vram_gu, vram_up, vram_dn);
        }
        Ok(())
    }

    /// True when the LFU cache has a fixed per-layer partition to fill from
    /// the streamed prompt weights.
    fn cache_pool_pct_enabled(&self) -> bool {
        self.cache_lfu && self.cache_slots.get() > 0 && self.cache_pool_start <= self.cache_slots.get()
    }

    /// Fill layer `layer`'s cache slots from the stream bank using the prompt's
    /// LFU frequency counts (`cache_freq`). Ranked experts fill the layer's
    /// fixed slots first, then its share of the shared pool slots. All copies
    /// run as async D2D on the compute queue (ordered after the MoE kernels
    /// that read the same bank); bookkeeping is updated in place so the very
    /// next decode resolve sees the new residents as hits.
    fn prompt_fill_layer_cache(&self, layer: usize, vram_gu: u64, vram_up: u64, vram_dn: u64) {
        let cfg = &self.model.cfg;
        let n_exp = cfg.n_expert;
        let info = &self.expert_info[layer];
        let gb = info.gate_bytes;
        let ub = info.up_bytes;
        let db = info.down_bytes;
        // Layer's fixed slots, then a per-layer slice of the shared pool.
        let start = self.cache_layer_start[layer];
        let quota = self.cache_layer_quota[layer];
        let pool_total = self.cache_pool_end.get().saturating_sub(self.cache_pool_start);
        let n_layer = cfg.n_layer.max(1);
        let pool_share = pool_total / n_layer;
        let pool_base = self.cache_pool_start + layer * pool_share;
        let pool_end = if layer + 1 == n_layer {
            self.cache_pool_end.get()
        } else {
            pool_base + pool_share
        };
        let mut slots: Vec<usize> = (start..(start + quota).min(self.cache_slots.get())).collect();
        for s in pool_base..pool_end.min(self.cache_pool_end.get()) {
            slots.push(s);
        }
        // Ranked prompt experts, best first. Default: adaptive recency policy
        // from `PfRecency` (per-layer holdout choice between uniform chunk
        // frequency and half-life 16/8 token decay). `HAOMANA_PFILL_RECENCY=0`
        // or short chunks fall back to the uniform LFU frequency ranking.
        let recency_on = std::env::var("HAOMANA_PFILL_RECENCY").ok().as_deref() != Some("0");
        let order: Vec<usize> = {
            let pf_order = if recency_on {
                self.pf_recency.borrow().ranked(layer, slots.len())
            } else {
                None
            };
            match pf_order {
                Some(o) => o,
                None => {
                    let freq = self.cache_freq.borrow();
                    let base = layer * n_exp;
                    let mut ranked: Vec<(u32, usize)> = (0..n_exp)
                        .map(|e| (freq[base + e], e))
                        .filter(|&(f, _)| f > 0)
                        .collect();
                    drop(freq);
                    // Highest frequency first; ties broken by lower expert id.
                    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                    ranked.into_iter().map(|(_, e)| e).collect()
                }
            }
        };
        if order.is_empty() {
            return;
        }
        let mut map = self.cache_map.borrow_mut();
        let mut slot_key = self.cache_slot_key.borrow_mut();
        let mut inflight = self.cache_inflight.borrow_mut();
        // Resident experts that belong in the target set keep their slots and
        // data. Only those inside the top `slots.len()` ranked prompt experts
        // are protected: the preload table's entries that the prompt ranks
        // lower must be evicted, otherwise the loop below would fill the
        // remaining slots with the lowest-ranked experts while the best ones
        // are never copied (measured 77.1% -> 82.4% first-token hit).
        // HAOMANA_PFILL_KEEP=0 restores the old keep-everything behaviour.
        let keep_old = std::env::var("HAOMANA_PFILL_KEEP").ok().as_deref() == Some("0");
        let keep_rank = if keep_old { order.len() } else { slots.len() };
        let mut kept_keys: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut kept_slots: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for &e in order.iter().take(keep_rank) {
            let key = ((layer as u32) << 8) | e as u32;
            if let Some(&s) = map.get(&key) {
                if s < slot_key.len() && slot_key[s] == Some(key) && !inflight[s]
                    && (keep_old || slots.contains(&s))
                {
                    kept_keys.insert(key);
                    kept_slots.insert(s);
                }
            }
        }
        let bank_slot = self.stream_bank_slot.borrow().clone();
        let mut slot_i = 0usize;
        for e in order.into_iter() {
            let key = ((layer as u32) << 8) | e as u32;
            if kept_keys.contains(&key) {
                continue;
            }
            // Routed-only streaming copies just the experts routed by this
            // chunk; a ranked expert that is neither resident nor in the bank
            // has no data to cache, so leave it out of the map.
            let j = bank_slot.get(e).copied().unwrap_or(u32::MAX);
            if j == u32::MAX {
                continue;
            }
            while slot_i < slots.len() && kept_slots.contains(&slots[slot_i]) {
                slot_i += 1;
            }
            if slot_i >= slots.len() {
                break;
            }
            let slot = slots[slot_i];
            slot_i += 1;
            if let Some(old) = slot_key[slot].take() {
                map.remove(&old);
            }
            map.insert(key, slot);
            slot_key[slot] = Some(key);
            inflight[slot] = false;
            let j = j as usize;
            let dst = self.slot_addr(slot);
            let _ = self.be.copy_d2d_async(dst, vram_gu + (j * gb) as u64, gb);
            let _ = self.be.copy_d2d_async(dst + gb as u64, vram_up + (j * ub) as u64, ub);
            let _ = self
                .be
                .copy_d2d_async(dst + (gb + ub) as u64, vram_dn + (j * db) as u64, db);
        }
    }

    /// Cross-token merged MoE for a prefill/verify window (`wsbs.len() <= 4`):
    /// one router/mixed host round trip per layer instead of one per token,
    /// GPU kernels launched for all tokens before the host CPU-miss work (so
    /// the CPU misses of every token overlap the GPU routed work), and combine
    /// per token. Per-token arithmetic and cache-admission order are identical
    /// to `moe_layer_dev_post` called token by token.
    fn moe_layer_mt(
        &self,
        layer: usize,
        wsbs: &[Ws],
        admits: &[Cell<usize>],
        bump_all: bool,
        defer_shared: bool,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;
        let topk = cfg.n_expert_used;
        let n_exp = cfg.n_expert;
        let lw = &self.layers[layer];
        let mw = lw.moe;
        let info = &self.expert_info[layer];
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let cpu_path = self.cpu_expert && !self.quiet.get();
        let prof = std::env::var_os("HAOMANA_MOE_PROF").is_some();
        let routed_copy = self.stream_routed_mode(m);
        // The bank mapping must postdate the last pool release: a released
        // slot's index must never be handed to a kernel. Routed-only mode
        // rebuilds its mapping below, after the routing, from the live cache
        // map, so a release since the previous mapping does not matter there.
        // The eager-prefetch mode depends on the mapping its worker started
        // with and still falls back to the cache path when it is stale.
        let stream_moe = self.stream_eligible(layer, m)
            && (routed_copy || self.stream_bank_gen.get() == self.pool_shrink_gen.get());
        let mut tphase = Instant::now();

        // 1. one host round trip for all router logits (+ mixed on the CPU path)
        let ts_ptr = (self.pinned_seq + (ROUTER_TS_SLOT as u64) * 8) as *const u64;
        let ts_prev = if defer_shared { unsafe { std::ptr::read_volatile(ts_ptr) } } else { 0 };
        // Router logits live contiguously in router_mt_dev (written by
        // moe_pre_router_mt with y_stride = n_expert): one D2H copy per layer
        // instead of m per-slot 1 KiB copies.
        self.be
            .copy_d2h_async(
                self.pinned_router_mt.get() as *mut u8,
                self.router_mt_dev.get(),
                m * n_exp * 4,
            )
            .map_err(|e| format!("mt copy router logits: {e}"))?;
        if cpu_path && !stream_moe {
            for b in 0..m {
                let dstm = self.pinned_mixed_mt.get() + (b * n * 4) as u64;
                self.be
                    .copy_d2h_async(dstm as *mut u8, wsbs[b].mixed, n * 4)
                    .map_err(|e| format!("mt copy mixed: {e}"))?;
            }
        }
        if defer_shared {
            // The caller only launched the router projection: the shared-expert
            // gate/up GEMMs depend on `mixed` but not on the routing, so put
            // them on the queue right after the router copies and wait only for
            // the copies (device timestamp) instead of draining the queue. The
            // GPU then computes the shared expert while the host routes.
            // A barrier between the copies and the timestamp orders the DMA
            // writes before the flag the host polls.
            self.bar()?;
            let ts_ok = self
                .be
                .append_timestamp(self.pinned_seq + (ROUTER_TS_SLOT as u64) * 8)
                .is_ok();
            self.moe_shared_gu_mt(layer, m)?;
            // The copy-engine H2D of the admitted experts blocks the host for
            // ~0.5 ms per 4 experts; issue it here so that block overlaps this
            // layer's GPU dense + router window instead of delaying the host
            // after the routed launches.
            if self.pump_enabled {
                self.stage_pump_commit()?;
            }
            if ts_ok {
                let t0 = Instant::now();
                let mut spins = 0u32;
                while unsafe { std::ptr::read_volatile(ts_ptr) } == ts_prev {
                    if t0.elapsed() > std::time::Duration::from_secs(5) {
                        break;
                    }
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins % 4096 == 0 {
                        std::thread::yield_now();
                    }
                }
            }
            if !ts_ok || unsafe { std::ptr::read_volatile(ts_ptr) } == ts_prev {
                // Backend without timestamps or a stalled timestamp: fall back
                // to the full-queue drain.
                self.be.sync_inner().map_err(|e| e.to_string())?;
            }
        } else {
            if self.pump_enabled {
                self.stage_pump_commit()?;
            }
            self.be.sync_inner().map_err(|e| e.to_string())?;
        }
        self.pts(layer * PTS_PER_LAYER + 6);
        if prof {
            moe_prof(0, tphase.elapsed().as_nanos() as u64);
            moe_prof(7, 1);
            tphase = Instant::now();
        }

        // 2. host routing (softmax + top-k) for every token
        // Tokens are independent here: run softmax/top-k in parallel across
        // the host cores (each token owns its slice of pinned_router_mt).
        // (A serial path for small m was tried and lost: letting the rayon
        // workers park makes the following CPU-miss parallel section pay the
        // thread wake-up cost, ~+3 ms/round vs ~-1.8 ms/round saved here.)
        use rayon::prelude::*;
        let router_base = self.pinned_router_mt.get();
        let n_exp_v = n_exp;
        let topk_v = topk;
        // Allocation-free routing (the old path allocated a 256-entry order
        // Vec and ran select_nth + sort for every token: ~330k allocations
        // per 8K prefill). One insertion pass keeps the same comparator
        // (higher logit first, lower expert id on ties) and the same sorted
        // selection order, so the weights are bitwise unchanged.
        let route_one = |b: usize| -> (Vec<usize>, Vec<f32>) {
            let logits = unsafe {
                std::slice::from_raw_parts_mut(
                    (router_base + (b * n_exp_v * 4) as u64) as *mut f32,
                    n_exp_v,
                )
            };
            cpu::softmax_inplace(logits);
            let k = topk_v.min(n_exp_v).min(64);
            let mut sel = [0usize; 64];
            let better = |a: usize, c: usize| -> bool {
                // Same ordering as the old comparator: logits[a] ahead of
                // logits[c] (descending), ties to the lower expert id.
                match logits[a].partial_cmp(&logits[c]) {
                    Some(std::cmp::Ordering::Greater) => true,
                    Some(std::cmp::Ordering::Less) => false,
                    _ => a < c,
                }
            };
            let mut n = 0usize;
            for e in 0..n_exp_v {
                if n < k {
                    let mut j = n;
                    while j > 0 && better(e, sel[j - 1]) {
                        sel[j] = sel[j - 1];
                        j -= 1;
                    }
                    sel[j] = e;
                    n += 1;
                } else if k > 0 && better(e, sel[k - 1]) {
                    let mut j = k - 1;
                    while j > 0 && better(e, sel[j - 1]) {
                        sel[j] = sel[j - 1];
                        j -= 1;
                    }
                    sel[j] = e;
                }
            }
            let mut out_sel: Vec<usize> = Vec::with_capacity(k);
            let mut wsum = 0.0f32;
            for i in 0..k {
                out_sel.push(sel[i]);
                wsum += logits[sel[i]];
            }
            let weights: Vec<f32> = out_sel.iter().map(|&e| logits[e] / wsum).collect();
            (out_sel, weights)
        };
        // Serial routing for tiny windows avoids the rayon wake-up cost that
        // would otherwise be paid again by the CPU-miss parallel section.
        let route_serial = m <= 4 && std::env::var("HAOMANA_ROUTE_SERIAL").ok().as_deref() != Some("0");
        let routed: Vec<(Vec<usize>, Vec<f32>)> = if route_serial {
            (0..m).map(route_one).collect()
        } else {
            wide_pool().install(|| (0..m).into_par_iter().map(route_one).collect())
        };
        let mut sels: Vec<Vec<usize>> = Vec::with_capacity(m);
        let mut wvecs: Vec<Vec<f32>> = Vec::with_capacity(m);
        for (b, (sel, weights)) in routed.into_iter().enumerate() {
            if !self.quiet.get() {
                let mut buf = [0u8; 8];
                let k = topk.min(8);
                for i in 0..k {
                    buf[i] = sel[i] as u8;
                }
                if self.batch_mode.get() {
                    let mut br = self.batch_routes.borrow_mut();
                    if let Some(r) = br.get_mut(b) {
                        r.extend_from_slice(&buf[..k]);
                    }
                } else if let Some(f) = self.route_trace.borrow_mut().as_mut() {
                    let _ = f.write_all(&buf[..k]);
                }
            }
            sels.push(sel);
            wvecs.push(weights);
        }
        if prof {
            moe_prof(1, tphase.elapsed().as_nanos() as u64);
            tphase = Instant::now();
        }
        // Record the routed experts of a speculative verify window so accepted
        // draft rows can be committed to the LFU cache after acceptance.
        if !bump_all && self.verify_capture.get() {
            let vm = self.verify_m.get();
            let vt = self.verify_topk.get();
            if vm == m && vt == topk {
                let mut routes = self.verify_routes.borrow_mut();
                let base = layer * m * topk;
                if routes.len() >= base + m * topk {
                    for b in 0..m {
                        let off = base + b * topk;
                        for (i, &e) in sels[b].iter().enumerate() {
                            routes[off + i] = e as u16;
                        }
                    }
                }
            }
        }

        if stream_moe {
            // Stream MoE computes exclusively on the GPU and never touches the
            // expert cache, but the prompt's routing still carries strong
            // hotness signal: record it in the LFU table so the first decode
            // tokens admit prompt-hot experts instead of evicting them.
            if bump_all && self.cache_lfu && self.cpu_expert && !self.quiet.get() {
                let mut pf = self.pf_recency.borrow_mut();
                for b in 0..m {
                    self.bump_freq(layer, &sels[b]);
                    pf.bump(layer, &sels[b], b);
                }
            }
            let prompt_fill = bump_all && self.cache_lfu && self.cpu_expert && !self.quiet.get();
            if routed_copy {
                let mut used = vec![false; n_exp];
                for b in 0..m {
                    for &e in sels[b].iter() {
                        if e < n_exp {
                            used[e] = true;
                        }
                    }
                }
                let ids: Vec<usize> = (0..n_exp).filter(|&e| used[e]).collect();
                self.stream_select_bank(layer, Some(&ids));
                *self.prev_layer_routed.borrow_mut() = ids;
            }
            return self.moe_layer_stream_mt(layer, wsbs, &sels, &wvecs, prompt_fill, routed_copy);
        }

        // 3. resolve experts per token (heat/route/cache order as in the single path)
        let mut hit_bases: Vec<Vec<u64>> = Vec::with_capacity(m);
        let mut hit_weights: Vec<Vec<f32>> = Vec::with_capacity(m);
        let mut misses: Vec<Vec<(usize, f32)>> = Vec::with_capacity(m);
        for b in 0..m {
            if cpu_path {
                {
                    let mut heat = self.heat.borrow_mut();
                    for &e in sels[b].iter() {
                        let h = &mut heat[layer][e];
                        *h = h.saturating_add(1);
                    }
                }
                // In speculative verify only slot 0 is the real pending token;
                // draft rows may be rejected, so keep their routes out of the
                // LFU frequency table to avoid polluting the hot set.
                static VBUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let vbump = *VBUMP.get_or_init(|| std::env::var_os("HAOMANA_VERIFY_BUMP_ALL").is_some());
                if bump_all || b == 0 || vbump {
                    self.bump_freq(layer, &sels[b]);
                }
                let (hb, hw, ms) = self.resolve_experts_cpu(layer, &sels[b], &wvecs[b], &admits[b]);
                hit_bases.push(hb);
                hit_weights.push(hw);
                misses.push(ms);
            } else {
                let bases = self.resolve_experts_stream(layer, &sels[b])?;
                hit_bases.push(bases);
                hit_weights.push(wvecs[b].clone());
                misses.push(Vec::new());
                // resolve_experts_stream stages through the shared pinned_exp
                // buffer and enqueues async H2D copies; wait for them before the
                // next token overwrites that buffer.
                if b + 1 < m {
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                }
            }
        }
        // B2 / B1-bus for verify windows: missed experts held in the pinned
        // host pool are appended to each row's GPU hit list (the routed MoE
        // kernels read those weights over PCIe), while the CPU computes the
        // remaining misses. In a window the GPU leg is otherwise idle while
        // the CPU dissects the misses, so moving pinned misses to the bus
        // relieves the CPU-side memory bandwidth instead of lengthening the
        // GPU leg (unlike warm single-token decode, where the pilot lost).
        if cpu_path && self.bus_misses && self.host_pool_pinned_slots > 0 {
            for b in 0..m {
                if misses[b].is_empty() {
                    continue;
                }
                let offered = misses[b].len() as u64;
                let mut keep = Vec::with_capacity(misses[b].len());
                for &(e, w) in misses[b].iter() {
                    if let Some(s) = self.host_pool_pinned_slot(layer, e) {
                        hit_bases[b].push(self.pool_ptr(s));
                        hit_weights[b].push(w);
                    } else {
                        keep.push((e, w));
                    }
                }
                let moved = offered - keep.len() as u64;
                self.bus_offered.set(self.bus_offered.get() + offered);
                self.bus_moved.set(self.bus_moved.get() + moved);
                misses[b] = keep;
            }
        }
        if cpu_path {
            self.offload_gpu_misses(layer, &mut misses, &mut hit_bases, &mut hit_weights)?;
        }
        if !bump_all && cpu_path {
            // HAOMANA_MISS_PROF: per-row miss distribution of a verify window.
            miss_prof_layer(layer, m, topk, &misses);
        }
        if prof {
            let mut hseen = [false; 256];
            let mut hit_total = 0u64;
            let mut hit_uniq = 0u64;
            for b in 0..m {
                for &e in sels[b].iter() {
                    if !misses[b].iter().any(|&(me, _)| me == e) {
                        hit_total += 1;
                        if e < 256 && !hseen[e] {
                            hseen[e] = true;
                            hit_uniq += 1;
                        } else if e >= 256 {
                            hit_uniq += 1;
                        }
                    }
                }
            }
            moe_prof(10, hit_total);
            moe_prof(11, hit_uniq);
        }
        if prof {
            let mut seen = [false; 256];
            let mut total = 0u64;
            let mut uniq = 0u64;
            for ms in misses.iter() {
                for &(e, _) in ms.iter() {
                    total += 1;
                    if e < 256 && !seen[e] {
                        seen[e] = true;
                        uniq += 1;
                    } else if e >= 256 {
                        uniq += 1;
                    }
                }
            }
            moe_prof(8, total);
            moe_prof(9, uniq);
            moe_prof(2, tphase.elapsed().as_nanos() as u64);
            tphase = Instant::now();
        }
        // 3b. Verify window (m <= 4) on the decode ESIMD routed MoE kernels:
        // each token runs the same gate/up+act, down and combine kernels as
        // single-token decode (h <= 8 hits per token), which are much faster
        // than the grouped OpenCL jobs at these token counts and reuse the
        // decode numerics. Misses stay on the CPU path; the shared gate/up was
        // already computed by moe_shared_gu_mt and the ESIMD kernel's two tail
        // work-groups fuse shared act + g_gate. HAOMANA_VERIFY_ESIMD=0 falls
        // back to the grouped path.
        let verify_esimd = std::env::var("HAOMANA_VERIFY_ESIMD").ok().as_deref() != Some("0")
            && m <= 4
            && !bump_all
            && cpu_path
            && !stream_moe
            && self.sycl_dense
            && self.sycl_moe
            && info.gate_ty == 23
            && info.up_ty == 23
            && info.down_ty == 12
            && info.ff == ff
            && n % 256 == 0
            && ff % 256 == 0
            && n % 4 == 0
            && ff % 2 == 0
            && hit_bases.iter().all(|hb| hb.len() <= 8 && hb.iter().all(|b| (b & 15) == 0))
            && wsbs.iter().all(|ws| {
                (ws.gu & 15) == 0
                    && (ws.acts & 15) == 0
                    && (ws.downs & 15) == 0
                    && (ws.mixed & 15) == 0
                    && (ws.g_gate & 15) == 0
            });
        if verify_esimd {
            let t_l0 = Instant::now();
            let sg_off = (2 * topk * ff) as u32;
            // Orders the shared gate/up GEMM (queued by moe_shared_gu_mt)
            // before the ESIMD kernels read gu[sg_off..] in their shared tail.
            self.bar()?;
            let moe_mt = m >= 2
                && self.moe_mt_dev != 0
                && std::env::var("HAOMANA_VERIFY_MOE_MT").ok().as_deref() != Some("0");
            if moe_mt {
                // Multi-token routed MoE: one launch for all m tokens each for
                // gate/up+act and down (was 2*m launches). Per-token bases and
                // hit counts go to device memory once per layer (bytes
                // 0..272: bases u64[4*8] then hs u32[4]).
                let pin = self.moe_mt_pin as *mut u8;
                unsafe {
                    let pb = pin as *mut u64;
                    for b in 0..m {
                        for i in 0..8 {
                            let v = hit_bases[b].get(i).copied().unwrap_or(0);
                            std::ptr::write_unaligned(pb.add(b * 8 + i), v);
                        }
                    }
                    let ph = pin.add(256) as *mut u32;
                    for b in 0..m {
                        std::ptr::write_unaligned(ph.add(b), hit_bases[b].len() as u32);
                    }
                }
                self.be
                    .copy_h2d_async(self.moe_mt_dev, pin as *const u8, 272)
                    .map_err(|e| format!("mt moe meta h2d: {e}"))?;
                self.bar()?;
                let stride_u = stride as u32;
                let wg_gu = (((8 * ff / 2).div_ceil(32)) + 2) as u32;
                self.be
                    .launch_wg(
                        "esimd_moe_gu_act_mt",
                        &[
                            KernelArg::Ptr(wsbs[0].acts),
                            KernelArg::Ptr(wsbs[0].mixed),
                            KernelArg::Ptr(self.moe_mt_dev),
                            KernelArg::Ptr(self.moe_mt_dev + 256),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(ff as u32),
                            KernelArg::U32(info.gate_bytes as u32),
                            KernelArg::U32(info.gate_rb as u32),
                            KernelArg::Ptr(wsbs[0].gu),
                            KernelArg::Ptr(lw.gil),
                            KernelArg::Ptr(wsbs[0].g_gate),
                            KernelArg::U32(sg_off),
                            KernelArg::U32(wg_gu),
                            KernelArg::U32(stride_u),
                            KernelArg::U32(m as u32),
                        ],
                        [(m as u32) * wg_gu, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("mt esimd_moe_gu_act_mt: {e}"))?;
                self.bar()?;
                let wg_dn = ((9 * n).div_ceil(128)) as u32;
                self.be
                    .launch_wg(
                        "esimd_moe_down_mt",
                        &[
                            KernelArg::Ptr(wsbs[0].downs),
                            KernelArg::Ptr(wsbs[0].acts),
                            KernelArg::Ptr(self.moe_mt_dev),
                            KernelArg::Ptr(self.moe_mt_dev + 256),
                            KernelArg::Ptr(mw.down.ptr),
                            KernelArg::U32((info.gate_bytes + info.up_bytes) as u32),
                            KernelArg::U32(mw.down.row_bytes as u32),
                            KernelArg::U32(ff as u32),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(info.down_rb as u32),
                            KernelArg::U32(wg_dn),
                            KernelArg::U32(stride_u),
                            KernelArg::U32(m as u32),
                        ],
                        [(m as u32) * wg_dn, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("mt esimd_moe_down_mt: {e}"))?;
            } else {
            // Routed gate/up + act (+ shared act & g_gate tail) per token.
                for b in 0..m {
                    let ws = &wsbs[b];
                    let hb = &hit_bases[b];
                    let h = hb.len();
                    let bsel = |i: usize| -> u64 { if i < h { hb[i] } else { 0 } };
                    let mut args: Vec<KernelArg> = Vec::with_capacity(20);
                    args.push(KernelArg::Ptr(ws.acts));
                    args.push(KernelArg::Ptr(ws.mixed));
                    for i in 0..8 {
                        args.push(KernelArg::U64(bsel(i)));
                    }
                    args.push(KernelArg::U32(n as u32));
                    args.push(KernelArg::U32(ff as u32));
                    args.push(KernelArg::U32(h as u32));
                    args.push(KernelArg::U32(info.gate_bytes as u32));
                    args.push(KernelArg::U32(info.gate_rb as u32));
                    args.push(KernelArg::Ptr(ws.gu));
                    args.push(KernelArg::Ptr(lw.gil));
                    args.push(KernelArg::Ptr(ws.g_gate));
                    args.push(KernelArg::U32(sg_off));
                    args.push(KernelArg::U32((h * ff) as u32));
                    let grid = ((h * ff / 2).div_ceil(32) + 2) as u32;
                    self.be
                        .launch_wg("esimd_moe_gu_act", &args, [grid.max(2), 1, 1], 32)
                        .map_err(|e| format!("mt esimd_moe_gu_act: {e}"))?;
                }
                self.bar()?;
                // Routed down (Q4_K) + shared down (Q8_0) per token.
                for b in 0..m {
                    let ws = &wsbs[b];
                    let hb = &hit_bases[b];
                    let h = hb.len();
                    let bsel = |i: usize| -> u64 { if i < h { hb[i] } else { 0 } };
                    let mut args: Vec<KernelArg> = Vec::with_capacity(16);
                    args.push(KernelArg::Ptr(ws.downs));
                    args.push(KernelArg::Ptr(ws.acts));
                    for i in 0..8 {
                        args.push(KernelArg::U64(bsel(i)));
                    }
                    args.push(KernelArg::Ptr(mw.down.ptr));
                    args.push(KernelArg::U32((info.gate_bytes + info.up_bytes) as u32));
                    args.push(KernelArg::U32(mw.down.row_bytes as u32));
                    args.push(KernelArg::U32(ff as u32));
                    args.push(KernelArg::U32(n as u32));
                    args.push(KernelArg::U32(h as u32));
                    args.push(KernelArg::U32(info.down_rb as u32));
                    let grid = ((h + 1) * n).div_ceil(128) as u32;
                    self.be
                        .launch_wg("esimd_moe_down", &args, [grid, 1, 1], 32)
                        .map_err(|e| format!("mt esimd_moe_down: {e}"))?;
                }
                }
            if prof {
                moe_prof(4, t_l0.elapsed().as_nanos() as u64);
                tphase = Instant::now();
            }
            // CPU misses run on the host while the GPU executes the kernels
            // above; their weighted partials are uploaded before combine.
            let any_cpu = misses.iter().any(|ms| !ms.is_empty());
            let mut used_cpu = vec![false; m];
            let t_call = if any_cpu {
                if !self.pump_enabled {
                    self.flush_staging()?;
                }
                let mixed_hosts: Vec<&[f32]> = (0..m)
                    .map(|b| unsafe {
                        std::slice::from_raw_parts(
                            (self.pinned_mixed_mt.get() + (b * n * 4) as u64) as *const f32,
                            n,
                        )
                    })
                    .collect();
                let t_cpu = Instant::now();
                let partials = self.cpu_experts_partial_mt(layer, &mixed_hosts, &misses)?;
                if self.perf.enabled {
                    self.perf
                        .tok_cpu_ns
                        .set(self.perf.tok_cpu_ns.get() + t_cpu.elapsed().as_nanos() as u64);
                }
                for b in 0..m {
                    if misses[b].is_empty() {
                        continue;
                    }
                    unsafe {
                        let dst = (self.pinned_partial_mt.get() + (b * n * 4) as u64) as *mut f32;
                        std::ptr::copy_nonoverlapping(partials[b].as_ptr(), dst, n);
                    }
                    self.be
                        .copy_h2d_async(
                            wsbs[b].cpu_partial,
                            (self.pinned_partial_mt.get() + (b * n * 4) as u64) as *const u8,
                            n * 4,
                        )
                        .map_err(|e| format!("mt copy cpu partial: {e}"))?;
                    used_cpu[b] = true;
                }
                Some(t_cpu.elapsed())
            } else {
                None
            };
            if prof {
                moe_prof(5, t_call.map(|d| d.as_nanos() as u64).unwrap_or(0));
                tphase = Instant::now();
            }
            self.bar()?;
            self.bar()?;
            if moe_mt {
                // Multi-token combine: per-token use_cpu + routing weights go
                // to device memory (bytes 272..416), one launch for all rows.
                let pin = self.moe_mt_pin as *mut u8;
                unsafe {
                    let pc = pin.add(272) as *mut u32;
                    for b in 0..m {
                        std::ptr::write_unaligned(pc.add(b), used_cpu[b] as u32);
                    }
                    let pw = pin.add(288) as *mut f32;
                    for b in 0..m {
                        for i in 0..8 {
                            let v = if i < hit_bases[b].len() { hit_weights[b][i] } else { 0.0 };
                            std::ptr::write_unaligned(pw.add(b * 8 + i), v);
                        }
                    }
                }
                self.be
                    .copy_h2d_async(self.moe_mt_dev + 272, (self.moe_mt_pin + 272) as *const u8, 144)
                    .map_err(|e| format!("mt moe comb meta h2d: {e}"))?;
                self.bar()?;
                self.be
                    .launch_wg(
                        "hm_moe_combine_v2_mt",
                        &[
                            KernelArg::Ptr(wsbs[0].block_out),
                            KernelArg::Ptr(wsbs[0].downs),
                            KernelArg::Ptr(wsbs[0].g_gate),
                            KernelArg::Ptr(wsbs[0].cpu_partial),
                            KernelArg::Ptr(self.moe_mt_dev + 256),
                            KernelArg::Ptr(self.moe_mt_dev + 272),
                            KernelArg::Ptr(self.moe_mt_dev + 288),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(m as u32),
                            KernelArg::U32(stride as u32),
                        ],
                        [m as u32, n.div_ceil(256) as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("mt hm_moe_combine_v2_mt: {e}"))?;
            } else {
            // Combine per token with the decode kernel (downs[h*n] is the
                // shared row for this token; routing weights are scalar args).
                for b in 0..m {
                    let ws = &wsbs[b];
                    let hb = &hit_bases[b];
                    let h = hb.len();
                    let wsel = |i: usize| -> f32 { if i < h { hit_weights[b][i] } else { 0.0 } };
                    self.be
                        .launch(
                            "hm_moe_combine_v2_args",
                            &[
                                KernelArg::Ptr(ws.block_out),
                                KernelArg::Ptr(ws.downs),
                                KernelArg::Ptr(ws.g_gate),
                                KernelArg::Ptr(ws.cpu_partial),
                                KernelArg::U32(n as u32),
                                KernelArg::U32(h as u32),
                                KernelArg::U32(used_cpu[b] as u32),
                                KernelArg::F32(wsel(0)),
                                KernelArg::F32(wsel(1)),
                                KernelArg::F32(wsel(2)),
                                KernelArg::F32(wsel(3)),
                                KernelArg::F32(wsel(4)),
                                KernelArg::F32(wsel(5)),
                                KernelArg::F32(wsel(6)),
                                KernelArg::F32(wsel(7)),
                            ],
                            [wg(n), 1, 1],
                        )
                        .map_err(|e| format!("mt hm_moe_combine_v2_args: {e}"))?;
                }
                }
            self.bar()?;
            self.pts(layer * PTS_PER_LAYER + 12);
            if prof {
                moe_prof(6, tphase.elapsed().as_nanos() as u64);
            }
            return Ok(());
        }

        // Admissions are only used after this chunk (inflight until stage_wait),
        // so their DMA is issued after the GPU kernels below, overlapping the
        // host CPU-miss work instead of blocking the GPU kernels behind a barrier.

        // 4. upload compact routing weights for all tokens in one copy (the
        // per-token hit bases are only consumed via the job tables on this
        // path; per-token strided copies cost ~0.38 ms/layer on L0).
        unsafe {
            let pw = self.pinned_weights_mt.get() as *mut f32;
            for b in 0..m {
                for (i, &w) in hit_weights[b].iter().enumerate() {
                    *pw.add(b * topk + i) = w;
                }
            }
        }
        self.be
            .copy_h2d_async(
                self.moe_w_dev.get(),
                self.pinned_weights_mt.get() as *const u8,
                m * topk * 4,
            )
            .map_err(|e| format!("mt copy routing weights: {e}"))?;
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 7);
        if prof {
            moe_prof(3, tphase.elapsed().as_nanos() as u64);
            tphase = Instant::now();
        }

        let slm_moe = m >= 32
            && std::env::var_os("HAOMANA_XMX_SLM").map_or(true, |v| v != "0")
            && std::env::var_os("HAOMANA_XMX_MOE").map_or(true, |v| v != "0")
            && ff == 512
            && info.gate_ty == 23
            && info.up_ty == 23
            && info.down_ty == 12
            && info.gate_rb == info.up_rb
            && n % 512 == 0;
        // 4b. Expert-major job tables: group hit uses by expert base and pack
        // up to 16 tokens per job for the SLM XMX MoE kernels (8 for the
        // scalar grouped kernels) so one weight decode serves all of them.
        let topk_cfg = topk;
        let max_uses = self.prefill_batch * topk_cfg;
        let job_slots = if slm_moe { 16usize } else { 8usize };
        let ptr_entries = max_uses * job_slots;
        let ptr_bytes = ptr_entries * 8;
        let mut meta_host: Vec<u32> = vec![0; m];
        let mut by_base: std::collections::HashMap<u64, Vec<(usize, usize)>> =
            std::collections::HashMap::new();
        for b in 0..m {
            let h = hit_bases[b].len();
            meta_host[b] = h as u32;
            for i in 0..h {
                by_base.entry(hit_bases[b][i]).or_default().push((b, i));
            }
        }
        let mut job_base: Vec<u64> = Vec::new();
        let mut job_m: Vec<u32> = Vec::new();
        let mut job_x: Vec<u64> = Vec::new();
        let mut job_yg: Vec<u64> = Vec::new();
        let mut job_yu: Vec<u64> = Vec::new();
        let mut job_xa: Vec<u64> = Vec::new();
        let mut job_yd: Vec<u64> = Vec::new();
        for (base, entries) in by_base.into_iter() {
            for chunk in entries.chunks(job_slots) {
                job_base.push(base);
                job_m.push(chunk.len() as u32);
                for mslot in 0..job_slots {
                    let (b, i) = if mslot < chunk.len() { chunk[mslot] } else { chunk[0] };
                    job_x.push(wsbs[b].mixed);
                    job_yg.push(wsbs[b].gu + (i * ff) as u64 * 4);
                    job_yu.push(wsbs[b].gu + ((topk_cfg + i) * ff) as u64 * 4);
                    job_xa.push(wsbs[b].acts + (i * ff) as u64 * 4);
                    job_yd.push(wsbs[b].downs + (i * n) as u64 * 4);
                }
            }
        }
        let n_jobs = job_base.len();
        if n_jobs > max_uses {
            return Err(format!("moe jobs {n_jobs} > {max_uses}"));
        }
        {
            let arrs: [&Vec<u64>; 5] = [&job_x, &job_yg, &job_yu, &job_xa, &job_yd];
            for (a, arr) in arrs.iter().enumerate() {
                let dst = (self.moe_use_pinned + (a * ptr_bytes) as u64) as *mut u64;
                unsafe {
                    for (i, &v) in arr.iter().enumerate() {
                        *dst.add(i) = v;
                    }
                }
                if n_jobs > 0 {
                    self.be
                        .copy_h2d_async(
                            self.moe_use_dev[a],
                            dst as *const u8,
                            n_jobs * job_slots * 8,
                        )
                        .map_err(|e| format!("mt copy job ptrs {a}: {e}"))?;
                }
            }
            let base_off = 5 * ptr_bytes;
            let meta_off = base_off + max_uses * 8;
            let bdst = (self.moe_use_pinned + base_off as u64) as *mut u64;
            let mdst = (self.moe_use_pinned + meta_off as u64) as *mut u32;
            unsafe {
                for i in 0..n_jobs {
                    *bdst.add(i) = job_base[i];
                    *mdst.add(i) = job_m[i];
                }
            }
            if n_jobs > 0 {
                self.be
                    .copy_h2d_async(self.moe_use_dev[5], bdst as *const u8, n_jobs * 8)
                    .map_err(|e| format!("mt copy job bases: {e}"))?;
                self.be
                    .copy_h2d_async(self.moe_use_dev[6], mdst as *const u8, n_jobs * 4)
                    .map_err(|e| format!("mt copy job m: {e}"))?;
            }
            let mp = self.moe_meta_pinned as *mut u32;
            unsafe {
                for b in 0..m {
                    *mp.add(b) = meta_host[b];
                }
            }
            self.be
                .copy_h2d_async(self.moe_meta_dev, mp as *const u8, m * 4)
                .map_err(|e| format!("mt copy moe meta: {e}"))?;
        }

        // 5. routed gate/up: one job launch per unique-expert token group
        self.pts(layer * PTS_PER_LAYER + 8);
        if n_jobs > 0 {
            if slm_moe {
                self.be
                    .launch_wg(
                        "xmx_moe_gu",
                        &[
                            KernelArg::Ptr(self.moe_use_dev[0]),
                            KernelArg::Ptr(self.moe_use_dev[1]),
                            KernelArg::Ptr(self.moe_use_dev[2]),
                            KernelArg::Ptr(self.moe_use_dev[5]),
                            KernelArg::Ptr(0),
                            KernelArg::Ptr(self.moe_use_dev[6]),
                            KernelArg::I32(n as i32),
                            KernelArg::I32(2),
                            KernelArg::I32(info.gate_bytes as i32),
                            KernelArg::I32(info.gate_rb as i32),
                            KernelArg::I32(1),
                        ],
                        [2 * n_jobs as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("mt xmx_moe_gu: {e}"))?;
            } else {
                self.be
                    .launch_wg(
                        "hm_moe_gu_grouped_iq4",
                        &[
                            KernelArg::Ptr(self.moe_use_dev[0]),
                            KernelArg::Ptr(self.moe_use_dev[5]),
                            KernelArg::Ptr(self.moe_use_dev[1]),
                            KernelArg::Ptr(self.moe_use_dev[2]),
                            KernelArg::Ptr(self.moe_use_dev[6]),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(ff as u32),
                            KernelArg::U32(info.gate_bytes as u32),
                            KernelArg::U32((info.gate_bytes / ff) as u32),
                        ],
                        [((2 * ff).div_ceil(32)) as u32, n_jobs as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("mt hm_moe_gu_grouped_iq4: {e}"))?;
            }
            self.bar()?;
        }
        self.pts(layer * PTS_PER_LAYER + 9);
        // 6. routed + shared act and shared gate for all tokens (one launch)
        let sg_off = (2 * topk_cfg * ff) as u32;
        self.be
            .launch_wg(
                "hm_moe_act_uses_mt",
                &[
                    KernelArg::Ptr(wsbs[0].acts),
                    KernelArg::Ptr(wsbs[0].gu),
                    KernelArg::Ptr(wsbs[0].mixed),
                    KernelArg::Ptr(lw.gil),
                    KernelArg::Ptr(wsbs[0].g_gate),
                    KernelArg::Ptr(self.moe_meta_dev),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(ff as u32),
                    KernelArg::U32(topk_cfg as u32),
                    KernelArg::U32(stride as u32),
                    KernelArg::U32(sg_off),
                    KernelArg::U32((topk_cfg * ff) as u32),
                ],
                [(topk_cfg + 2) as u32, m as u32, 1],
                64,
            )
            .map_err(|e| format!("mt hm_moe_act_uses_mt: {e}"))?;
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 10);
        // 7. routed down: grouped Q4_K jobs + shared down batched GEMV
        if n_jobs > 0 {
            if slm_moe {
                self.be
                    .launch_wg(
                        "xmx_moe_down",
                        &[
                            KernelArg::Ptr(self.moe_use_dev[3]),
                            KernelArg::Ptr(self.moe_use_dev[4]),
                            KernelArg::Ptr(self.moe_use_dev[4]),
                            KernelArg::Ptr(self.moe_use_dev[5]),
                            KernelArg::Ptr(self.moe_use_dev[6]),
                            KernelArg::I32(ff as i32),
                            KernelArg::I32((n / 512) as i32),
                            KernelArg::I32((info.gate_bytes + info.up_bytes) as i32),
                            KernelArg::I32(info.down_rb as i32),
                            KernelArg::I32(0),
                        ],
                        [((n / 512) * n_jobs) as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("mt xmx_moe_down: {e}"))?;
            } else {
                self.be
                    .launch_wg(
                        "hm_moe_down_grouped_q4k",
                        &[
                            KernelArg::Ptr(self.moe_use_dev[3]),
                            KernelArg::Ptr(self.moe_use_dev[4]),
                            KernelArg::Ptr(self.moe_use_dev[5]),
                            KernelArg::Ptr(self.moe_use_dev[6]),
                            KernelArg::U32((info.gate_bytes + info.up_bytes) as u32),
                            KernelArg::U32(ff as u32),
                            KernelArg::U32(n as u32),
                            KernelArg::U32((info.down_bytes / n) as u32),
                        ],
                        [n.div_ceil(32) as u32, n_jobs as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("mt hm_moe_down_grouped_q4k: {e}"))?;
            }
        }
        let y_sh = self.wsb_base.get() + (self.ws_off.downs + topk_cfg * n) as u64 * 4;
        let x_sh = self.wsb_base.get() + (self.ws_off.acts + topk_cfg * ff) as u64 * 4;
        self.launch_gemv_mt(mw.down.ty, y_sh, x_sh, &mw.down, 0, 0.0, m, stride, stride)?;
        self.pts(layer * PTS_PER_LAYER + 11);
        if std::env::var_os("HAOMANA_MOE_GPU_PROF").is_some() {
            self.be.sync_inner().map_err(|e| e.to_string())?;
            moe_prof(12, (tphase.elapsed().as_nanos()) as u64);
            tphase = Instant::now();
        }
        if prof {
            moe_prof(4, tphase.elapsed().as_nanos() as u64);
            tphase = Instant::now();
        }
        // Admitted experts are staged through the pump (copy hidden in the next
        // layer's dense window), or synchronously here when the pump is off.
        let any_cpu = misses.iter().any(|ms| !ms.is_empty());
        let t_gap0 = Instant::now();
        if !self.pump_enabled && any_cpu {
            self.flush_staging()?;
        }
        let t_pump = t_gap0.elapsed();
        // 8. CPU misses run on the host while the GPU finishes the kernels above
        let mut used_cpu = vec![false; m];
        let t_call = if any_cpu {
            let t_cpu = Instant::now();
            let mixed_hosts: Vec<&[f32]> = (0..m)
                .map(|b| unsafe {
                    std::slice::from_raw_parts(
                        (self.pinned_mixed_mt.get() + (b * n * 4) as u64) as *const f32,
                        n,
                    )
                })
                .collect();
            let partials = self.cpu_experts_partial_mt(layer, &mixed_hosts, &misses)?;
            if self.perf.enabled {
                self.perf
                    .tok_cpu_ns
                    .set(self.perf.tok_cpu_ns.get() + t_cpu.elapsed().as_nanos() as u64);
            }
            let t_pc0 = Instant::now();
            for b in 0..m {
                if misses[b].is_empty() {
                    continue;
                }
                unsafe {
                    let dst = (self.pinned_partial_mt.get() + (b * n * 4) as u64) as *mut f32;
                    std::ptr::copy_nonoverlapping(partials[b].as_ptr(), dst, n);
                }
                self.be
                    .copy_h2d_async(
                        wsbs[b].cpu_partial,
                        (self.pinned_partial_mt.get() + (b * n * 4) as u64) as *const u8,
                        n * 4,
                    )
                    .map_err(|e| format!("mt copy cpu partial: {e}"))?;
                used_cpu[b] = true;
            }
            Some((t_cpu.elapsed(), t_pc0.elapsed()))
        } else {
            None
        };
        if std::env::var_os("HAOMANA_CPU_PROF").is_some() {
            let (call, pcopy) = t_call.unwrap_or((std::time::Duration::ZERO, std::time::Duration::ZERO));
            eprintln!(
                "[cpu-gap] L{layer} pump={:.3} call={:.3} pcopy={:.3} ms",
                t_pump.as_secs_f64() * 1e3,
                call.as_secs_f64() * 1e3,
                pcopy.as_secs_f64() * 1e3
            );
        }
        if prof {
            moe_prof(5, tphase.elapsed().as_nanos() as u64);
            tphase = Instant::now();
        }
        // Update the per-token meta flags (used_cpu bit) and combine all tokens.
        {
            let mp = self.moe_meta_pinned as *mut u32;
            unsafe {
                for b in 0..m {
                    let v = *mp.add(b) & 0xff;
                    *mp.add(b) = v | if used_cpu[b] { 1u32 << 8 } else { 0 };
                }
            }
            self.be
                .copy_h2d_async(self.moe_meta_dev, mp as *const u8, m * 4)
                .map_err(|e| format!("mt copy moe meta flags: {e}"))?;
        }
        self.bar()?;
        // 9. combine all tokens in one launch
        self.be
            .launch_wg(
                "hm_moe_combine_uses_mt",
                &[
                    KernelArg::Ptr(wsbs[0].block_out),
                    KernelArg::Ptr(wsbs[0].downs),
                    KernelArg::Ptr(self.moe_w_dev.get()),
                    KernelArg::Ptr(wsbs[0].g_gate),
                    KernelArg::Ptr(wsbs[0].cpu_partial),
                    KernelArg::Ptr(self.moe_meta_dev),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(topk_cfg as u32),
                    KernelArg::U32(stride as u32),
                    KernelArg::U32(topk_cfg as u32),
                ],
                [n.div_ceil(256) as u32, m as u32, 1],
                256,
            )
            .map_err(|e| format!("mt hm_moe_combine_uses_mt: {e}"))?;
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 12);
        if std::env::var_os("HAOMANA_MOE_GPU_PROF").is_some() {
            self.be.sync_inner().map_err(|e| e.to_string())?;
            moe_prof(13, (tphase.elapsed().as_nanos()) as u64);
        }
        if prof {
            moe_prof(6, tphase.elapsed().as_nanos() as u64);
        }
        Ok(())
    }

    // ------------------------------------------------------------------ PLE (device)

    /// PLE update on device: host only gathers the 3-gram table rows into `emb`;
    /// projections, grouped norms, the gate-value and the dilated-conv residual
    /// all run as kernels on the device-resident r and ple_ring.
    fn ple_update_dev(&self, s: &mut Session) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let t0 = s.last_token.ok_or_else(|| "PLE: no current token".to_string())?;
        let p1 = s.tokens.last().copied().unwrap_or(-1);
        let p2 = if s.tokens.len() >= 2 { s.tokens[s.tokens.len() - 2] } else { -1 };
        let ws = self.ws;
        self.ple_update_ws(&ws, t0, p1, p2, s.ple_head, 0, false)?;
        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_dilation;
        s.ple_head = (s.ple_head + 1) % state_len;
        Ok(())
    }

    /// N-gram PLE row ids for one token given its previous two tokens.
    fn ple_rows_for(&self, t0: i32, p1: i32, p2: i32) -> Vec<usize> {
        let cfg = &self.model.cfg;
        let n_heads = cfg.ple_heads_per_ngram * (cfg.ple_ngram - 1);
        let eos = cfg.ple_eos;
        let s1 = if p1 < 0 || p1 == eos { eos } else { p1 };
        let s2 = if p2 < 0 || p2 == eos || s1 == eos { eos } else { p2 };
        let mut rows = Vec::with_capacity(n_heads);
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
            rows.push((mixed % vocab + cfg.ple_offsets[h]) as usize);
        }
        rows
    }

    /// Asynchronously prefetch the file-backed PLE n-gram rows for a batch of
    /// (t0, p1, p2) tokens before layer 0 gives the OS time to complete the
    /// random reads while the GPU runs the first dense layer.
    pub(super) fn ple_prefetch_entries(&self, entries: &[(i32, i32, i32)]) {
        let cfg = &self.model.cfg;
        if cfg.ple_layer.is_none() {
            return;
        }
        let table = match self.model.ple_table.as_ref() {
            Some(t) => t,
            None => return,
        };
        let tw = match Weight::new(table, "per_layer_token_embd.weight") {
            Ok(w) => w,
            Err(_) => return,
        };
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(entries.len() * 16);
        for &(t0, p1, p2) in entries {
            for r in self.ple_rows_for(t0, p1, p2) {
                if r < tw.nrows {
                    let s = tw.row_slice(r);
                    ranges.push((s.as_ptr() as usize, s.len()));
                }
            }
        }
        prefetch_virtual_memory(&ranges);
    }

    /// Prefetch PLE rows for a chunk starting at `pos0` (`chunk_token_at`
    /// resolves the two previous tokens, including within-chunk ones).
    pub(super) fn ple_prefetch_chunk(&self, s: &Session, pos0: usize, chunk: &[i32]) {
        if self.model.cfg.ple_layer.is_none() {
            return;
        }
        let entries: Vec<(i32, i32, i32)> = chunk
            .iter()
            .enumerate()
            .map(|(b, &t0)| {
                let p = (pos0 + b) as isize;
                (
                    t0,
                    chunk_token_at(s, chunk, pos0, p - 1),
                    chunk_token_at(s, chunk, pos0, p - 2),
                )
            })
            .collect();
        self.ple_prefetch_entries(&entries);
    }

    #[allow(clippy::too_many_arguments)]
    /// PLE layer for a whole prefill chunk in a handful of launches: the
    /// n-gram embeddings of all tokens are staged in one pass (dequantised on
    /// the host in parallel, one pinned slice per slot), the key/value
    /// projections run as multi-token GEMVs and prep/gate/norm/commit as one
    /// launch each over (stream, token). Only the conv ring is order-sensitive:
    /// a token's taps read earlier tokens of the chunk straight from their
    /// slots and older positions from the ring, which is rewritten once after
    /// all commits. `rows[b]` holds token b's table rows (as `ple_rows_for`).
    fn ple_update_mt(&self, wsbs: &[Ws], head0: usize, rows: &[Vec<usize>]) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let hc_dim = hc * n;
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let o = &self.ws_off;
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
        let tw = Weight::new(table, "per_layer_token_embd.weight")?;
        if tw.ne0 != head_dim {
            return Err(format!("PLE table row width {} != {head_dim}", tw.ne0));
        }
        if rows.len() != m {
            return Err(format!("PLE: {} row lists for {m} tokens", rows.len()));
        }
        let pinned = self.pinned_ple_mt.get();
        let bad = std::sync::atomic::AtomicBool::new(false);
        use rayon::prelude::*;
        (0..m).into_par_iter().for_each(|b| {
            if rows[b].len() != n_heads {
                bad.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            let emb = unsafe {
                std::slice::from_raw_parts_mut((pinned + (b * n * 4) as u64) as *mut f32, n)
            };
            let mut buf = vec![0f32; head_dim];
            for h in 0..n_heads {
                let row = rows[b][h];
                match tw.dequant_row(row, &mut buf) {
                    Ok(()) => {}
                    Err(e) => {
                        bad.store(true, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("[gpu] PLE row {row}: {e}");
                        return;
                    }
                }
                for v in buf.iter_mut() {
                    *v = round_bf16(*v);
                }
                emb[h * head_dim..(h + 1) * head_dim].copy_from_slice(&buf);
            }
        });
        if bad.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("PLE: embedding row out of range".to_string());
        }
        for b in 0..m {
            let src = (pinned + (b * n * 4) as u64) as *const u8;
            self.be
                .copy_h2d_async(wsbs[b].ple_emb, src, n * 4)
                .map_err(|e| format!("upload ple emb: {e}"))?;
        }
        self.bar()?;
        let ple = self
            .ple
            .as_ref()
            .ok_or_else(|| "PLE: device weights not loaded".to_string())?;
        let emb0 = self.ws_field0(o.ple_emb);
        self.launch_gemv_mt(ple.key.ty, self.ws_field0(o.ple_key), emb0, &ple.key, 0, 0.0, m, stride, stride)?;
        self.launch_gemv_mt(ple.value.ty, self.ws_field0(o.ple_value), emb0, &ple.value, 0, 0.0, m, stride, stride)?;
        self.bar()?;
        let mu = m as u32;
        let su = stride as u32;
        let kc = self.ws_field0(o.ple_key);
        let key_n = self.ws_field0(o.ple_key_n);
        let query_n = self.ws_field0(o.ple_query_n);
        let gated = self.ws_field0(o.ple_gated);
        let normed = self.ws_field0(o.ple_normed);
        self.be
            .launch(
                "hm_ple_prep_mt",
                &[
                    KernelArg::Ptr(key_n),
                    KernelArg::Ptr(query_n),
                    KernelArg::Ptr(kc),
                    KernelArg::Ptr(self.ws_field0(o.r)),
                    KernelArg::Ptr(ple.norm_key),
                    KernelArg::Ptr(ple.norm_query),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(cfg.rms_eps),
                    KernelArg::U32(su),
                ],
                [hc as u32, mu, 1],
            )
            .map_err(|e| format!("hm_ple_prep_mt: {e}"))?;
        self.bar()?;
        let inv_sqrt = 1.0f32 / (n as f32).sqrt();
        self.be
            .launch(
                "hm_ple_gate_mt",
                &[
                    KernelArg::Ptr(gated),
                    KernelArg::Ptr(key_n),
                    KernelArg::Ptr(query_n),
                    KernelArg::Ptr(self.ws_field0(o.ple_value)),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(inv_sqrt),
                    KernelArg::U32(su),
                ],
                [hc as u32, mu, 1],
            )
            .map_err(|e| format!("hm_ple_gate_mt: {e}"))?;
        self.bar()?;
        self.be
            .launch(
                "hm_ple_norm_mt",
                &[
                    KernelArg::Ptr(normed),
                    KernelArg::Ptr(gated),
                    KernelArg::Ptr(ple.norm_conv),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(cfg.rms_eps),
                    KernelArg::U32(su),
                ],
                [hc as u32, mu, 1],
            )
            .map_err(|e| format!("hm_ple_norm_mt: {e}"))?;
        self.bar()?;
        let state_len = (cfg.ple_conv_kernel.max(1) - 1).max(1) * cfg.ple_dilation;
        self.be
            .launch(
                "hm_ple_commit_mt",
                &[
                    KernelArg::Ptr(self.ws_field0(o.r)),
                    KernelArg::Ptr(self.ws.ple_ring),
                    KernelArg::Ptr(gated),
                    KernelArg::Ptr(normed),
                    KernelArg::Ptr(ple.conv_w),
                    KernelArg::U32(head0 as u32),
                    KernelArg::U32(state_len as u32),
                    KernelArg::U32(hc_dim as u32),
                    KernelArg::U32(cfg.ple_conv_kernel as u32),
                    KernelArg::U32(cfg.ple_dilation as u32),
                    KernelArg::U32(mu),
                    KernelArg::U32(su),
                ],
                [wg(hc_dim), mu, 1],
            )
            .map_err(|e| format!("hm_ple_commit_mt: {e}"))?;
        self.bar()?;
        self.be
            .launch(
                "hm_ple_ring_write",
                &[
                    KernelArg::Ptr(self.ws.ple_ring),
                    KernelArg::Ptr(normed),
                    KernelArg::U32(head0 as u32),
                    KernelArg::U32(state_len as u32),
                    KernelArg::U32(hc_dim as u32),
                    KernelArg::U32(mu),
                    KernelArg::U32(su),
                ],
                [wg(hc_dim), 1, 1],
            )
            .map_err(|e| format!("hm_ple_ring_write: {e}"))?;
        self.bar()?;
        Ok(())
    }

    fn ple_update_ws(&self, ws: &Ws, t0: i32, p1: i32, p2: i32, head: usize, slot: usize, force_gemv: bool) -> Result<(), String> {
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
        let rows = self.ple_rows_for(t0, p1, p2);
        let tw = Weight::new(table, "per_layer_token_embd.weight")?;
        if tw.ne0 != head_dim {
            return Err(format!("PLE table row width {} != {head_dim}", tw.ne0));
        }
        // Each token slot owns its own slice of the persistent pinned staging
        // buffer, so the async H2D copy does not need a host sync before
        // returning (no per-token GPU drain).
        let emb_base = if force_gemv && self.pinned_ple_mt.get() != 0 {
            self.pinned_ple_mt.get() + (slot * n * 4) as u64
        } else {
            self.pinned_ple_dec
        };
        let emb_ptr = emb_base as *mut f32;
        let emb = unsafe { std::slice::from_raw_parts_mut(emb_ptr, n) };
        let mut buf = vec![0f32; head_dim];
        for h in 0..n_heads {
            let row = rows[h] as usize;
            if row >= tw.nrows {
                return Err(format!("PLE row {row} out of range {}", tw.nrows));
            }
            tw.dequant_row(row, &mut buf)?;
            for v in buf.iter_mut() {
                *v = round_bf16(*v);
            }
            emb[h * head_dim..(h + 1) * head_dim].copy_from_slice(&buf);
        }
        let ple = self.ple.as_ref().ok_or_else(|| "PLE: device weights not loaded".to_string())?;
        self.be
            .copy_h2d_async(ws.ple_emb, emb_ptr as *const u8, n * 4)
            .map_err(|e| format!("upload ple emb: {e}"))?;
        self.bar()?;
        if let Some(pb) = self.batch_ple {
            if !force_gemv {
                self.launch_batch(&pb, 0)?;
            } else {
                // Per-slot PLE buffers: keep the exact same batch GEMV kernel
                // as the decode path so the reduction order matches bitwise.
                let desc_buf = self.prefill_ple_desc.get()
                    + (slot * 2 * std::mem::size_of::<BatchDesc>()) as u64;
                let tmp = BatchRef::new(desc_buf, 8192, &[ws.ple_key, ws.ple_value]);
                self.launch_batch(&tmp, 0)?;
            }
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
        Ok(())
    }

    // -------------------------------------------------------- batched prefill

    /// (Re)initialise device-side recurrent state for a fresh session.
    fn ensure_device_state(&self, s: &mut Session) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let hc_dim = cfg.hc * cfg.hidden_size;
        if s.gpu_tag != self.state_tag || s.pos == 0 {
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
        Ok(())
    }

    /// Hyper-connection read for `wsbs.len()` tokens: per-token norm, then
    /// batched down/inject/up-mix so each dense weight row is read once.
    fn gr_read_mt(&self, layer: usize, ffn: bool, fuse_write: bool, wsbs: &[Ws]) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let lw = &self.layers[layer];
        let (gamma, w_down, w_inject, w_up) = if ffn {
            (lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_inject, lw.hc_ffn_up)
        } else {
            (lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_inject, lw.hc_attn_up)
        };
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let ws0 = wsbs[0];
        self.be
            .launch_wg(
                "hm_gr_norm_w_mt",
                &[
                    KernelArg::Ptr(ws0.xn),
                    KernelArg::Ptr(ws0.xq),
                    KernelArg::Ptr(ws0.r),
                    KernelArg::Ptr(gamma),
                    KernelArg::Ptr(ws0.block_out),
                    KernelArg::Ptr(ws0.inject),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::F32(cfg.rms_eps),
                    KernelArg::U32(if fuse_write { 1 } else { 0 }),
                    KernelArg::U32(stride as u32),
                ],
                [hc as u32, m as u32, 1],
                256,
            )
            .map_err(|e| format!("hm_gr_norm_w_mt: {e}"))?;
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 16);
        let o = &self.ws_off;
        let xq0 = self.ws_field0(o.xq);
        let lo0 = self.ws_field0(o.lo);
        let inj0 = self.ws_field0(o.inject);
        // Fused hyper-connection down + inject (both Q8_0, same x): one launch
        // for verify/small windows (m <= 8). `HAOMANA_GEMV_FUSE=0` restores two.
        let fuse_hc = self.sycl_dense
            && m <= 8
            && std::env::var("HAOMANA_GEMV_FUSE").ok().as_deref() != Some("0")
            && w_down.ty == 8
            && w_inject.ty == 8
            && w_down.k % 256 == 0
            && w_inject.k % 256 == 0
            && w_down.ptr != 0
            && w_inject.ptr != 0
            && (xq0 & 15) == 0
            && (lo0 & 15) == 0
            && (inj0 & 15) == 0
            && stride % 4 == 0;
        if fuse_hc {
            let ks0 = mt_ks(w_down.n, m);
            let ks1 = mt_ks(w_inject.n, m);
            let rg = w_down.n.div_ceil((32 / ks0) as usize)
                + w_inject.n.div_ceil((32 / ks1) as usize);
            let grid = (rg * m.div_ceil(4)).max(1) as u32;
            self.be
                .launch_wg(
                    "esimd_gemv_mt2",
                    &[
                        KernelArg::Ptr(xq0),
                        KernelArg::Ptr(lo0),
                        KernelArg::Ptr(inj0),
                        KernelArg::Ptr(w_down.ptr),
                        KernelArg::Ptr(w_inject.ptr),
                        KernelArg::U32(w_down.n as u32),
                        KernelArg::U32(w_inject.n as u32),
                        KernelArg::U32(w_down.k as u32),
                        KernelArg::U32(w_inject.k as u32),
                        KernelArg::U32(ks0),
                        KernelArg::U32(ks1),
                        KernelArg::U32(2),
                        KernelArg::F32(1.0f32 / hc as f32),
                        KernelArg::U32(1),
                        KernelArg::F32(0.0),
                        KernelArg::U32(m as u32),
                        KernelArg::U32(stride as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [grid, 1, 1],
                    32,
                )
                .map_err(|e| format!("esimd_gemv_mt2: {e}"))?;
        } else {
            self.launch_gemv_mt(w_down.ty, lo0, xq0, &w_down, 2, 1.0f32 / hc as f32, m, stride, stride)?;
            self.launch_gemv_mt(w_inject.ty, inj0, xq0, &w_inject, 1, 0.0, m, stride, stride)?;
        }
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 17);
        let mixed0 = self.ws_field0(o.mixed);
        let xn0 = self.ws_field0(o.xn);
        // Prefill chunks route the Q6_K up projection through the SLM-tiled
        // DPAS GEMM (into the hc_dim-sized ws.gate scratch) and apply the
        // sigmoid mix in a small elementwise kernel afterwards. The fused
        // OpenCL kernel stays for small m / other weight types.
        let split_up = m >= 8
            && std::env::var_os("HAOMANA_XMX_SLM").map_or(true, |v| v != "0")
            && w_up.ty == 14
            && w_up.k % 256 == 0
            && w_up.n % 256 == 0
            && w_up.n >= 512
            && stride % 16 == 0;
        if split_up {
            let gate0 = self.ws_field0(o.gate);
            self.launch_gemv_mt(w_up.ty, gate0, lo0, &w_up, 0, 0.0, m, stride, stride)?;
            self.bar()?;
            self.be
                .launch_wg(
                    "hm_gr_up_apply_mt",
                    &[
                        KernelArg::Ptr(mixed0),
                        KernelArg::Ptr(gate0),
                        KernelArg::Ptr(xn0),
                        KernelArg::U32(n as u32),
                        KernelArg::U32(hc as u32),
                        KernelArg::U32(m as u32),
                        KernelArg::U32(stride as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [n.div_ceil(256) as u32, m as u32, 1],
                    256,
                )
                .map_err(|e| format!("hm_gr_up_apply_mt: {e}"))?;
        } else {
            let esimd_up = self.sycl_dense
            && self.sycl_upmix
                && w_up.k == 256
                && n % 8 == 0
                && (hc == 1 || hc == 2 || hc == 4)
                && w_up.ty == 14
                && lo0 % 16 == 0
                && xn0 % 16 == 0
                && mixed0 % 16 == 0
                && stride % 4 == 0;
            if esimd_up {
                let grid = (8 * n.div_ceil(64)).max(1) as u32;
                self.be
                    .launch_wg(
                        "esimd_gr_up_mix",
                        &[
                            KernelArg::Ptr(mixed0),
                            KernelArg::Ptr(lo0),
                            KernelArg::Ptr(w_up.ptr),
                            KernelArg::Ptr(xn0),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(hc as u32),
                            KernelArg::U32(w_up.ty),
                            KernelArg::U32(m as u32),
                            KernelArg::U32(stride as u32),
                            KernelArg::U32(stride as u32),
                        ],
                        [grid * (m as u32), 1, 1],
                        32,
                    )
                    .map_err(|e| format!("esimd_gr_up_mix (mt): {e}"))?;
            } else {
                // One launch for the whole chunk: kernel slice grid.y handles up to 8
                // tokens per work-group (HM_MT_MAXM).
                self.be
                    .launch_wg(
                        "hm_gr_up_mix_mt",
                        &[
                            KernelArg::Ptr(mixed0),
                            KernelArg::Ptr(lo0),
                            KernelArg::Ptr(w_up.ptr),
                            KernelArg::Ptr(xn0),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(w_up.k as u32),
                            KernelArg::U32(hc as u32),
                            KernelArg::U32(w_up.ty),
                            KernelArg::U32(w_up.row_bytes as u32),
                            KernelArg::U32(m as u32),
                            KernelArg::U32(stride as u32),
                            KernelArg::U32(stride as u32),
                        ],
                        [n.div_ceil(8) as u32, m.div_ceil(8) as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_gr_up_mix_mt: {e}"))?;
            }
        }
        self.bar()?;
        Ok(())
    }

    /// Final hyper-connection read + up-mix for one token (last prefill slot).
    fn gr_read_out_last(&self, ws: &Ws, fuse_write: bool) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        self.be
            .launch_wg(
                "hm_gr_norm_w",
                &[
                    KernelArg::Ptr(ws.xn),
                    KernelArg::Ptr(ws.xq),
                    KernelArg::Ptr(ws.r),
                    KernelArg::Ptr(self.out_hc_norm),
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
            .map_err(|e| format!("hm_gr_norm_w (out): {e}"))?;
        self.bar()?;
        self.launch_gemv_mt(
            self.out_hc_down.ty,
            ws.lo,
            ws.xq,
            &self.out_hc_down,
            2,
            1.0f32 / hc as f32,
            1,
            0,
            0,
        )?;
        self.bar()?;
        let w_up = &self.out_hc_up;
        if self.sycl_dense
            && self.sycl_upmix
            && w_up.k == 256
            && n % 8 == 0
            && (hc == 1 || hc == 2 || hc == 4)
            && w_up.ty == 14
        {
            let grid = (8 * n.div_ceil(64)).max(1) as u32;
            self.be
                .launch_wg(
                    "esimd_gr_up_mix",
                    &[
                        KernelArg::Ptr(ws.mixed),
                        KernelArg::Ptr(ws.lo),
                        KernelArg::Ptr(w_up.ptr),
                        KernelArg::Ptr(ws.xn),
                        KernelArg::U32(n as u32),
                        KernelArg::U32(hc as u32),
                        KernelArg::U32(w_up.ty),
                        KernelArg::U32(1),
                        KernelArg::U32(0),
                        KernelArg::U32(0),
                    ],
                    [grid, 1, 1],
                    32,
                )
                .map_err(|e| format!("esimd_gr_up_mix (out): {e}"))?;
        } else {
            self.be
                .launch_wg(
                    "hm_gr_up_mix_mt",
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
                        KernelArg::U32(1),
                        KernelArg::U32(0),
                        KernelArg::U32(0),
                    ],
                    [n.div_ceil(8) as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_gr_up_mix_mt (out): {e}"))?;
        }
        self.bar()?;
        Ok(())
    }

    /// Batched GDN layer: projections for all tokens in one pass, conv + delta
    /// rule sequentially per token (state recurrence), then batched out-proj.
    fn gdn_layer_mt(&self, layer: usize, wsbs: &[Ws]) -> Result<(), String> {
        let lw = &self.layers[layer];
        let (qkv_w, gate_w, out_w, alpha_w, beta_w) = match lw.attn {
            AttnW::Gdn { qkv, gate, out, alpha, beta } => (qkv, gate, out, alpha, beta),
            _ => return Err(format!("gdn_layer_mt called on non-recurrent layer {layer}")),
        };
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let o = &self.ws_off;
        let mixed0 = self.ws_field0(o.mixed);
        // Fused GDN projections (qkv/gate Q5_K + alpha/beta Q8_0 share x):
        // one launch instead of four for verify/small windows (m <= 8).
        // `HAOMANA_GEMV_FUSE=0` restores the per-matrix launches.
        let y_qkv = self.ws_field0(o.qkv);
        let y_gate = self.ws_field0(o.z);
        let y_alpha = self.ws_field0(o.alpha);
        let y_beta = self.ws_field0(o.beta_raw);
        let fuse_gdn = self.sycl_dense
            && m <= 8
            && std::env::var("HAOMANA_GEMV_FUSE").ok().as_deref() != Some("0")
            && qkv_w.ty == 13
            && gate_w.ty == 13
            && alpha_w.ty == 8
            && beta_w.ty == 8
            && qkv_w.k % 256 == 0
            && gate_w.k % 256 == 0
            && alpha_w.k % 256 == 0
            && beta_w.k % 256 == 0
            && qkv_w.ptr != 0
            && gate_w.ptr != 0
            && alpha_w.ptr != 0
            && beta_w.ptr != 0
            && (mixed0 & 15) == 0
            && (y_qkv & 15) == 0
            && (y_gate & 15) == 0
            && (y_alpha & 15) == 0
            && (y_beta & 15) == 0
            && stride % 4 == 0;
        if fuse_gdn {
            let ks0 = mt_ks(qkv_w.n, m);
            let ks1 = mt_ks(gate_w.n, m);
            let ks2 = mt_ks(alpha_w.n, m);
            let ks3 = mt_ks(beta_w.n, m);
            let rg = qkv_w.n.div_ceil((32 / ks0) as usize)
                + gate_w.n.div_ceil((32 / ks1) as usize)
                + alpha_w.n.div_ceil((32 / ks2) as usize)
                + beta_w.n.div_ceil((32 / ks3) as usize);
            let grid = (rg * m.div_ceil(4)).max(1) as u32;
            self.be
                .launch_wg(
                    "esimd_gemv_mt4",
                    &[
                        KernelArg::Ptr(mixed0),
                        KernelArg::Ptr(y_qkv),
                        KernelArg::Ptr(y_gate),
                        KernelArg::Ptr(y_alpha),
                        KernelArg::Ptr(y_beta),
                        KernelArg::Ptr(qkv_w.ptr),
                        KernelArg::Ptr(gate_w.ptr),
                        KernelArg::Ptr(alpha_w.ptr),
                        KernelArg::Ptr(beta_w.ptr),
                        KernelArg::U32(qkv_w.n as u32),
                        KernelArg::U32(gate_w.n as u32),
                        KernelArg::U32(alpha_w.n as u32),
                        KernelArg::U32(beta_w.n as u32),
                        KernelArg::U32(qkv_w.k as u32),
                        KernelArg::U32(gate_w.k as u32),
                        KernelArg::U32(alpha_w.k as u32),
                        KernelArg::U32(beta_w.k as u32),
                        KernelArg::U32(ks0),
                        KernelArg::U32(ks1),
                        KernelArg::U32(ks2),
                        KernelArg::U32(ks3),
                        KernelArg::U32(m as u32),
                        KernelArg::U32(stride as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [grid, 1, 1],
                    32,
                )
                .map_err(|e| format!("esimd_gemv_mt4: {e}"))?;
        } else {
            self.launch_gemv_mt(qkv_w.ty, y_qkv, mixed0, &qkv_w, 0, 0.0, m, stride, stride)?;
            self.launch_gemv_mt(gate_w.ty, y_gate, mixed0, &gate_w, 0, 0.0, m, stride, stride)?;
            self.launch_gemv_mt(alpha_w.ty, y_alpha, mixed0, &alpha_w, 0, 0.0, m, stride, stride)?;
            self.launch_gemv_mt(beta_w.ty, y_beta, mixed0, &beta_w, 0, 0.0, m, stride, stride)?;
        }
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 13);
        // Multi-token recurrence is usable whenever no per-row MTP state
        // snapshots are requested: during prefill snap_active is 0, so the
        // per-token fallback (needed only to snapshot each verify row) is not
        // required and the chunk runs the batched kernels instead.
        let snap_active = self.mtp.as_ref().map_or(0, |m| m.snap_active.get());
        let gdn_mt = m >= 2 && self.model.cfg.ssm_state == 128 && snap_active == 0;
        if gdn_mt {
            self.gdn_recur_mt(layer, wsbs)?;
        }
        for (b, ws) in wsbs.iter().enumerate() {
            if !gdn_mt {
                self.gdn_recur_dev(layer, ws)?;
            }
            if let Some(m) = &self.mtp {
                let ns = m.snap_active.get();
                if ns > 0 && b < ns {
                    if let Some(gd) = self.layers[layer].gdn {
                        if let Some(&(co, cb, so, sb)) = m.snap_layer.get(layer) {
                            if cb > 0 || sb > 0 {
                                let dst = m.snap_buf + (b * m.snap_slot_bytes) as u64;
                                if cb > 0 {
                                    self.be
                                        .copy_d2d_async(dst + co as u64, gd.conv_state, cb)
                                        .map_err(|e| format!("snapshot conv L{layer}: {e}"))?;
                                }
                                if sb > 0 {
                                    self.be
                                        .copy_d2d_async(dst + so as u64, gd.state, sb)
                                        .map_err(|e| format!("snapshot state L{layer}: {e}"))?;
                                }
                                self.bar()?;
                            }
                        }
                    }
                }
            }
        }
        self.pts(layer * PTS_PER_LAYER + 14);
        self.launch_gemv_mt(
            out_w.ty,
            self.ws_field0(o.block_out),
            self.ws_field0(o.gy),
            &out_w,
            1,
            0.0,
            m,
            stride,
            stride,
        )?;
        self.bar()?;
        Ok(())
    }

    /// QSA attention for a chunk that reaches past the indexer top-k width,
    /// batched over all its tokens: one norm+RoPE(+pool) launch, one
    /// indexer-score launch, one host round trip for the whole score matrix,
    /// block-level top-k selection per token on the host, one gathered
    /// attention launch. Every kernel repeats the per-token arithmetic
    /// (`qsa_post_proj`) operation for operation.
    fn qsa_sparse_mt(&self, layer: usize, pos0: usize, wsbs: &[Ws]) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let idim = cfg.idx_dim;
        let ikh = cfg.idx_heads;
        let nh = cfg.n_head;
        let rblock = cfg.idx_block;
        let qd = self.qsa_devs.borrow()[layer]
            .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let o = &self.ws_off;
        let width_cap = self.qsa_width_cap;
        let qn0 = self.ws_field0(o.qsa_qn);
        let jobs = (nkv + nh + ikh + 1) as u32;
        let sprof = std::env::var_os("HAOMANA_QSA_SPROF").is_some();
        let mut tp = std::time::Instant::now();
        let (mut t_norm, mut t_sk, mut t_sel, mut t_h2d, mut nsel) = (0f64, 0f64, 0f64, 0f64, 0usize);

        if self.kv_quant == 3 || self.kv_quant == 1 || self.kv_quant == 2 {
            self.be
                .launch_wg(
                    "hm_qsa_norm_rope_mt_q",
                    &[
                        KernelArg::Ptr(self.rope_tab),
                        KernelArg::Ptr(self.ws_field0(o.qsa_kf)),
                        KernelArg::Ptr(qd.k_norm),
                        KernelArg::Ptr(qn0),
                        KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                        KernelArg::Ptr(qd.q_norm),
                        KernelArg::Ptr(self.ws_field0(o.qsa_iq)),
                        KernelArg::Ptr(qd.iq_norm),
                        KernelArg::Ptr(qd.dead),
                        KernelArg::Ptr(self.ws_field0(o.qsa_ikf)),
                        KernelArg::Ptr(qd.ik_norm),
                        KernelArg::Ptr(self.rope_inv),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(nh as u32),
                        KernelArg::U32(ikh as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(idim as u32),
                        KernelArg::U32(cfg.n_rot as u32),
                        KernelArg::U32(pos0 as u32),
                        KernelArg::F32(cfg.rms_eps),
                        KernelArg::Ptr(qd.pooled),
                        KernelArg::Ptr(qd.raw_cache),
                        KernelArg::U32(rblock as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [jobs, m as u32, 1],
                    64,
                )
                .map_err(|e| format!("hm_qsa_norm_rope_mt_q: {e}"))?;
            self.bar()?;
            if self.kv_quant != 3 {
                self.be
                    .launch_wg(
                        "hm_qsa_kv_quant_q8_mt",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_kf)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_vf)),
                            KernelArg::Ptr(qd.k_q),
                            KernelArg::Ptr(qd.k_s),
                            KernelArg::Ptr(qd.v_q),
                            KernelArg::Ptr(qd.v_s),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(self.kv_quant as u32),
                            KernelArg::U32(stride as u32),
                        ],
                        [nkv as u32, m as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_kv_quant_q8_mt (sparse): {e}"))?;
                self.bar()?;
            } else {
            self.be
                .launch_wg(
                    "hm_qsa_kv_quant_rk4_mt",
                    &[
                        KernelArg::Ptr(self.ws_field0(o.qsa_kf)),
                        KernelArg::Ptr(self.ws_field0(o.qsa_vf)),
                        KernelArg::Ptr(qd.k_q),
                        KernelArg::Ptr(qd.k_s),
                        KernelArg::Ptr(qd.v_q),
                        KernelArg::Ptr(qd.v_s),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(pos0 as u32),
                        KernelArg::U32(stride as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [nkv as u32, m as u32, 1],
                    256,
                )
                .map_err(|e| format!("hm_qsa_kv_quant_rk4_mt: {e}"))?;
            self.be
                .launch_wg(
                    "hm_qsa_q_rot_rk4_mt",
                    &[
                        KernelArg::Ptr(qn0),
                        KernelArg::Ptr(qn0),
                        KernelArg::U32(nh as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [nh as u32, m as u32, 1],
                    256,
                )
                .map_err(|e| format!("hm_qsa_q_rot_rk4_mt: {e}"))?;
            self.bar()?;
            }
        } else {
            self.be
                .launch_wg(
                    "hm_qsa_norm_rope_mt",
                    &[
                        KernelArg::Ptr(self.rope_tab),
                        KernelArg::Ptr(qd.k_cache),
                        KernelArg::Ptr(qd.k_norm),
                        KernelArg::Ptr(qn0),
                        KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                        KernelArg::Ptr(qd.q_norm),
                        KernelArg::Ptr(self.ws_field0(o.qsa_iq)),
                        KernelArg::Ptr(qd.iq_norm),
                        KernelArg::Ptr(qd.dead),
                        KernelArg::Ptr(self.ws_field0(o.qsa_ikf)),
                        KernelArg::Ptr(qd.ik_norm),
                        KernelArg::Ptr(self.rope_inv),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(nh as u32),
                        KernelArg::U32(ikh as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(idim as u32),
                        KernelArg::U32(cfg.n_rot as u32),
                        KernelArg::U32(pos0 as u32),
                        KernelArg::F32(cfg.rms_eps),
                        KernelArg::Ptr(qd.pooled),
                        KernelArg::Ptr(qd.raw_cache),
                        KernelArg::U32(rblock as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [jobs, m as u32, 1],
                    64,
                )
                .map_err(|e| format!("hm_qsa_norm_rope_mt: {e}"))?;
            self.bar()?;
        }
        if sprof {
            self.be.sync_inner().map_err(|e| e.to_string())?;
            t_norm = tp.elapsed().as_secs_f64() * 1e3;
            tp = std::time::Instant::now();
        }
        let nb_max = (pos0 + m) / rblock;
        let row = self.qsa_score_row;
        let strips = ((nb_max + 1).div_ceil(64 * 4)) as u32;
        // The device score buffer holds `qsa_score_sb` tokens at a time (32 MB
        // cap so 128K-context chunks do not allocate 537 MB); run the indexer
        // scoring in token sub-batches of that size.
        let sb_max = self.qsa_score_sb.max(1);
        let mut b0 = 0usize;
        while b0 < m {
            let sb = (m - b0).min(sb_max);
            self.be
                .launch_wg(
                    "hm_qsa_idx_score_mt",
                    &[
                        KernelArg::Ptr(self.qsa_scores_mt.get()),
                        KernelArg::Ptr(self.ws_field0(o.qsa_iq) + (b0 * stride) as u64 * 4),
                        KernelArg::Ptr(qd.pooled),
                        KernelArg::Ptr(qd.dead),
                        KernelArg::U32(idim as u32),
                        KernelArg::U32(ikh as u32),
                        KernelArg::U32((pos0 + b0) as u32),
                        KernelArg::U32(rblock as u32),
                        KernelArg::U32(row as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [strips, sb as u32, 1],
                    64,
                )
                .map_err(|e| format!("hm_qsa_idx_score_mt: {e}"))?;
            self.bar()?;
            let score_bytes = sb * row * 4;
            self.be
                .copy_d2h_async(self.pinned_scores_mt.get() as *mut u8, self.qsa_scores_mt.get(), score_bytes)
                .map_err(|e| format!("d2h indexer scores (mt): {e}"))?;
            // Spin on a device timestamp instead of blocking zeCommandListHostSynchronize
            // (10 blocking syncs per verify round cost several ms of host OS latency).
            let qts_ptr = (self.pinned_seq + (ROUTER_TS_SLOT as u64) * 8) as *const u64;
            let qts_prev = unsafe { std::ptr::read_volatile(qts_ptr) };
            self.bar()?;
            let qts_ok = self
                .be
                .append_timestamp(self.pinned_seq + (ROUTER_TS_SLOT as u64) * 8)
                .is_ok();
            if qts_ok {
                let t0 = std::time::Instant::now();
                while unsafe { std::ptr::read_volatile(qts_ptr) } == qts_prev
                    && t0.elapsed().as_secs_f64() < 2.0
                {
                    std::hint::spin_loop();
                }
            }
            if !qts_ok || unsafe { std::ptr::read_volatile(qts_ptr) } == qts_prev {
                self.be.sync_inner().map_err(|e| e.to_string())?;
            }
            if sprof {
                let now = std::time::Instant::now();
                t_sk += now.duration_since(tp).as_secs_f64() * 1e3;
                tp = now;
            }
            // Tokens still inside the top-k width attend every cell (contiguous
            // ids); the others select blocks. One nth-element over <= max_bid
            // blocks per token instead of a full sort over every cell.
            use rayon::prelude::*;
            let scores_host =
                unsafe { std::slice::from_raw_parts(self.pinned_scores_mt.get() as *const f32, sb * row) };
            let ids_addr = self.pinned_ids_mt.get() as usize;
            let qserial = sb <= 4 && std::env::var("HAOMANA_QSA_SERIAL_SEL").ok().as_deref() != Some("0");
            if qserial {
                let mut buf: Vec<u32> = Vec::new();
                for bb in 0..sb {
                    let b = b0 + bb;
                    let n_kv = pos0 + b + 1;
                    let out = unsafe {
                        std::slice::from_raw_parts_mut((ids_addr + b * width_cap * 4) as *mut u32, width_cap)
                    };
                    if n_kv <= width_cap {
                        for (t, v) in out.iter_mut().enumerate().take(n_kv) {
                            *v = t as u32;
                        }
                    } else {
                        qsa_select_cells(&scores_host[bb * row..], n_kv, rblock, width_cap, &mut buf);
                        out[..buf.len()].copy_from_slice(&buf);
                    }
                }
            } else {
                wide_pool().install(|| {
                    (0..sb).into_par_iter().for_each_init(Vec::new, |buf, bb| {
                        let b = b0 + bb;
                        let n_kv = pos0 + b + 1;
                        let out = unsafe {
                            std::slice::from_raw_parts_mut((ids_addr + b * width_cap * 4) as *mut u32, width_cap)
                        };
                        if n_kv <= width_cap {
                            for (t, v) in out.iter_mut().enumerate().take(n_kv) {
                                *v = t as u32;
                            }
                        } else {
                            qsa_select_cells(&scores_host[bb * row..], n_kv, rblock, width_cap, buf);
                            out[..buf.len()].copy_from_slice(buf);
                        }
                    })
                });
            }
            if sprof {
                let now = std::time::Instant::now();
                t_sel += now.duration_since(tp).as_secs_f64() * 1e3;
                tp = now;
                nsel = (0..sb).filter(|&bb| pos0 + b0 + bb + 1 > width_cap).count();
            }
            b0 += sb;
        }
        let id_bytes = m * width_cap * 4;
        self.be
            .copy_h2d_async(self.qsa_ids_mt.get(), self.pinned_ids_mt.get() as *const u8, id_bytes)
            .map_err(|e| format!("upload qsa ids (mt): {e}"))?;
        self.bar()?;
        if sprof {
            self.be.sync_inner().map_err(|e| e.to_string())?;
            t_h2d = tp.elapsed().as_secs_f64() * 1e3;
            eprintln!("[qsa-sprof] L{layer} pos0={pos0} m={m} nsel={nsel} norm={:.1} score={:.1} host_sel={:.1} h2d={:.1} ms", t_norm, t_sk, t_sel, t_h2d);
        }
        self.pts(layer * PTS_PER_LAYER + 14);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        // Small windows (verify / decode rows, m <= 4): the split-cell
        // attention parallelises the selected cells over nsplits work-groups
        // per (head, token), so the cold KV rows are read by many work-groups
        // at once instead of one group serialising behind its barriers.
        let kv_batch = self.kv_quant == 0 || self.kv_quant == 3;
        let split_mt = m <= 4
            && kv_batch
            && !matches!(
                std::env::var("HAOMANA_QSA_DEC_SPLIT").as_deref(),
                Ok("0") | Ok("false")
            );
        if split_mt {
            let ns_min = width_cap.div_ceil(288).max(1);
            let def_ns = if group == 8 && hd % 128 == 0 && self.qsa_dec_grp8() {
                width_cap.div_ceil(32)
            } else {
                width_cap.div_ceil(256)
            };
            let nsplits = def_ns.clamp(ns_min, QSA_DEC_MAXSPLIT);
            let pstride = hd + 4;
            let part_bytes = nh * nsplits * pstride * 4;
            let mut parts: Vec<u64> = Vec::with_capacity(m);
            let mut attns: Vec<u64> = Vec::with_capacity(m);
            for b in 0..m {
                // Each token has its own partial region (slices alias per token
                // since the merge runs right after the split kernel for it).
                parts.push(self.qsa_dec_part);
                attns.push(self.ws_field0(o.qsa_attn) + (b * stride) as u64 * 4);
                let _ = part_bytes;
            }
            for b in 0..m {
                let grp8 = group == 8 && hd % 128 == 0 && self.qsa_dec_grp8();
                if self.kv_quant == 0 {
                    let (dec_name, grid) = if grp8 {
                        ("hm_qsa_attn_dec_grp8", [nkv as u32, nsplits as u32, 1])
                    } else {
                        ("hm_qsa_attn_dec", [nh as u32, nsplits as u32, 1])
                    };
                    self.be
                        .launch_wg(
                            dec_name,
                            &[
                                KernelArg::Ptr(parts[b]),
                                KernelArg::Ptr(self.qsa_ids_mt.get() + (b * width_cap) as u64 * 4),
                                KernelArg::Ptr(qn0 + (b * stride) as u64 * 4),
                                KernelArg::Ptr(qd.k_cache),
                                KernelArg::Ptr(qd.v_cache),
                                KernelArg::U32((pos0 + b) as u32),
                                KernelArg::U32(nkv as u32),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(group as u32),
                                KernelArg::U32(width_cap as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::F32(scale),
                                KernelArg::U32(pstride as u32),
                                KernelArg::U32(1),
                            ],
                            grid,
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec (mt): {e}"))?;
                } else {
                    self.be
                        .launch_wg(
                            "hm_qsa_attn_dec_rk4",
                            &[
                                KernelArg::Ptr(parts[b]),
                                KernelArg::Ptr(self.qsa_ids_mt.get() + (b * width_cap) as u64 * 4),
                                KernelArg::Ptr(qn0 + (b * stride) as u64 * 4),
                                KernelArg::Ptr(qd.k_q),
                                KernelArg::Ptr(qd.k_s),
                                KernelArg::Ptr(qd.v_q),
                                KernelArg::Ptr(qd.v_s),
                                KernelArg::U32((pos0 + b) as u32),
                                KernelArg::U32(nkv as u32),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(group as u32),
                                KernelArg::U32(width_cap as u32),
                                KernelArg::U32(nsplits as u32),
                                KernelArg::F32(scale),
                                KernelArg::U32(pstride as u32),
                                KernelArg::U32(1),
                            ],
                            [nh as u32, nsplits as u32, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_attn_dec_rk4 (mt): {e}"))?;
                }
                self.bar()?;
                self.be
                    .launch_wg(
                        "hm_qsa_attn_dec_merge",
                        &[
                            KernelArg::Ptr(attns[b]),
                            KernelArg::Ptr(self.qsa_dec_part),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull) + (b * stride) as u64 * 4),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(nsplits as u32),
                            KernelArg::U32(pstride as u32),
                        ],
                        [nh as u32, 1, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_attn_dec_merge (mt): {e}"))?;
                self.bar()?;
            }
            return Ok(());
        }
        // The heads of a kv head attend the same cells: the grouped kernels
        // share each K/V row between heads. 8 heads per work-group in two
        // cell passes (online softmax; one pass, bit-identical to the per-head
        // kernel, while n_sel <= 1088) is the default; HAOMANA_QSA_ATTN_GRP=4
        // takes 4 heads per pass-free work-group (bit-identical output) and
        // =0 one work-group per query head.
        if self.kv_quant == 1 || self.kv_quant == 2 {
            self.be
                .launch_wg(
                    "hm_qsa_attn_v2_q8_mt",
                    &[
                        KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                        KernelArg::Ptr(self.qsa_ids_mt.get()),
                        KernelArg::Ptr(qn0),
                        KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                        KernelArg::Ptr(qd.k_q),
                        KernelArg::Ptr(qd.k_s),
                        KernelArg::Ptr(qd.v_q),
                        KernelArg::Ptr(qd.v_s),
                        KernelArg::U32(pos0 as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(width_cap as u32),
                        KernelArg::F32(scale),
                        KernelArg::U32(stride as u32),
                        KernelArg::U32(self.kv_quant as u32),
                        KernelArg::U32(1),
                    ],
                    [nh as u32, m as u32, 1],
                    256,
                )
                .map_err(|e| format!("hm_qsa_attn_v2_q8_mt (sparse): {e}"))?;
            self.bar()?;
            return Ok(());
        }
        if self.kv_quant == 3 {
            // Prefill rows (m > 4) with the 8-head group run the ESIMD DPAS
            // kernel on the packed cache (~5x the OpenCL rk4 kernel). Q and the
            // K levels are rounded to fp16 for DPAS, which moves ~4% of the
            // bf16 outputs by one ulp against the f32 OpenCL kernel.
            // `HAOMANA_QSA_RK4_XMX=0` keeps the OpenCL kernel; short rows
            // always take it.
            let xmx = group == 8
                && hd == 256
                && m > 4
                && self.qsa_rk4_lut.get() != 0
                && std::env::var("HAOMANA_QSA_RK4_XMX").ok().as_deref() != Some("0");
            if xmx {
                // Debug (HAOMANA_QSA_RK4_CHECK=1, first QSA layer only): run the
                // OpenCL kernel, read its output back per token, then run the
                // ESIMD kernel twice and compare all three results. The ESIMD
                // output stays in place afterwards. HAOMANA_QSA_RK4_CHECK=<path>
                // also dumps the layer's inputs for offline reproduction.
                let check = std::env::var_os("HAOMANA_QSA_RK4_CHECK").is_some()
                    && group == 8
                    && hd % 128 == 0
                    && layer == 3;
                if check {
                    let attn = self.ws_field0(o.qsa_attn);
                    let oargs = || {
                        vec![
                            KernelArg::Ptr(attn),
                            KernelArg::Ptr(self.qsa_ids_mt.get()),
                            KernelArg::Ptr(qn0),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                            KernelArg::Ptr(qd.k_q),
                            KernelArg::Ptr(qd.k_s),
                            KernelArg::Ptr(qd.v_q),
                            KernelArg::Ptr(qd.v_s),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(width_cap as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(stride as u32),
                        ]
                    };
                    let xargs = || {
                        let mut a = oargs();
                        a.push(KernelArg::Ptr(self.qsa_rk4_lut.get()));
                        a
                    };
                    self.be
                        .launch_wg("hm_qsa_attn_v2_rk4_sel_grp8b", &oargs(), [nkv as u32, m as u32, 1], 256)
                        .map_err(|e| format!("hm_qsa_attn_v2_rk4_sel_grp8b (check): {e}"))?;
                    self.bar()?;
                    let hbuf = self
                        .be
                        .alloc_host_pinned(nh * hd * 4)
                        .map_err(|e| format!("alloc rk4 check host: {e}"))?;
                    let row: &[f32] = unsafe { std::slice::from_raw_parts(hbuf as *const f32, nh * hd) };
                    let readback = |be: &dyn KernelBackend| -> Result<Vec<f32>, String> {
                        let mut v = Vec::with_capacity(m * nh * hd);
                        for b in 0..m {
                            be.copy_d2h(hbuf as *mut u8, attn + (b * stride) as u64 * 4, nh * hd * 4)
                                .map_err(|e| format!("d2h rk4 check: {e}"))?;
                            v.extend_from_slice(row);
                        }
                        Ok(v)
                    };
                    let ra = readback(self.be.as_ref())?;
                    self.be
                        .launch_wg("hm_qsa_attn_v2_rk4_sel_grp8b", &oargs(), [nkv as u32, m as u32, 1], 256)
                        .map_err(|e| format!("opencl 2nd (check): {e}"))?;
                    self.bar()?;
                    let ra2 = readback(self.be.as_ref())?;
                    self.be
                        .launch_wg("xmx_qsa_sparse_rk4", &xargs(), [(nkv * m) as u32, 1, 1], 32)
                        .map_err(|e| format!("xmx_qsa_sparse_rk4: {e}"))?;
                    self.bar()?;
                    let rb = readback(self.be.as_ref())?;
                    self.be
                        .launch_wg("xmx_qsa_sparse_rk4", &xargs(), [(nkv * m) as u32, 1, 1], 32)
                        .map_err(|e| format!("xmx 2nd (check): {e}"))?;
                    self.bar()?;
                    let rc = readback(self.be.as_ref())?;
                    let _ = self.be.free(hbuf);
                    let stab = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    let (mut ndiff, mut nbig, mut maxd, mut maxref) = (0usize, 0usize, 0f32, 0f32);
                    let mut bigdim = [0usize; 256];
                    let mut sample_b = usize::MAX;
                    for b in 0..m {
                        for h in 0..nh {
                            for d in 0..hd {
                                let i = b * nh * hd + h * hd + d;
                                let x = ra[i];
                                let y = rb[i];
                                maxref = maxref.max(x.abs());
                                if x.to_bits() != y.to_bits() {
                                    ndiff += 1;
                                    let dd = (x - y).abs();
                                    maxd = maxd.max(dd);
                                    if dd > 0.05 * (1.0 + x.abs()) {
                                        nbig += 1;
                                        bigdim[d] += 1;
                                        if sample_b == usize::MAX && h == 0 {
                                            sample_b = b;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let total = nh * hd * m;
                    eprintln!(
                        "[rk4-check] L{layer} pos0={pos0} m={m} stride={stride} width={width_cap} scale={scale:.6} differ={ndiff}/{total} big={nbig} max_abs={maxd:.4} max_ref={maxref:.3} | opencl rerun diffs={} esimd rerun diffs={}",
                        stab(&ra, &ra2),
                        stab(&rb, &rc)
                    );
                    eprintln!("[rk4-check] big per dim: {:?}", bigdim);
                    if sample_b != usize::MAX {
                        let b = sample_b;
                        for h in 0..2 {
                            let at = |arr: &[f32], d: usize| arr[b * nh * hd + h * hd + d];
                            eprintln!(
                                "[rk4-check] tok {b} head {h} ocl d0..8={:?} d124..132={:?} d248..256={:?}",
                                (0..8).map(|d| at(&ra, d)).collect::<Vec<_>>(),
                                (124..132).map(|d| at(&ra, d)).collect::<Vec<_>>(),
                                (248..256).map(|d| at(&ra, d)).collect::<Vec<_>>()
                            );
                            eprintln!(
                                "[rk4-check] tok {b} head {h} xmx d0..8={:?} d124..132={:?} d248..256={:?}",
                                (0..8).map(|d| at(&rb, d)).collect::<Vec<_>>(),
                                (124..132).map(|d| at(&rb, d)).collect::<Vec<_>>(),
                                (248..256).map(|d| at(&rb, d)).collect::<Vec<_>>()
                            );
                        }
                    }
                    // Optional one-shot input dump for offline reproduction.
                    static RK4_DUMPED: AtomicBool = AtomicBool::new(false);
                    let dump = std::env::var("HAOMANA_QSA_RK4_DUMP").ok();
                    if let Some(path) = dump {
                        if m >= 1024 && !RK4_DUMPED.swap(true, AtomicOrdering::SeqCst) {
                            let n_kv = pos0 + m;
                            let grab = |bytes: usize, src: u64| -> Result<Vec<u8>, String> {
                                let h = self
                                    .be
                                    .alloc_host_pinned(bytes)
                                    .map_err(|e| format!("alloc dump host: {e}"))?;
                                self.be
                                    .copy_d2h(h as *mut u8, src, bytes)
                                    .map_err(|e| format!("d2h dump: {e}"))?;
                                let v = unsafe { std::slice::from_raw_parts(h as *const u8, bytes) }.to_vec();
                                let _ = self.be.free(h);
                                Ok(v)
                            };
                            // qn / q_full: per-token strided rows, gathered into
                            // compact [m][nh*hd] / [m][nh*2*hd] blocks.
                            let mut qn = vec![0u8; m * nh * hd * 4];
                            let mut qf = vec![0u8; m * nh * 2 * hd * 4];
                            let hrow = self
                                .be
                                .alloc_host_pinned(nh * 2 * hd * 4)
                                .map_err(|e| format!("alloc dump row: {e}"))?;
                            let rowb: &[u8] =
                                unsafe { std::slice::from_raw_parts(hrow as *const u8, nh * 2 * hd * 4) };
                            for b in 0..m {
                                self.be
                                    .copy_d2h(hrow as *mut u8, qn0 + (b * stride) as u64 * 4, nh * hd * 4)
                                    .map_err(|e| format!("d2h dump qn: {e}"))?;
                                qn[b * nh * hd * 4..][..nh * hd * 4].copy_from_slice(&rowb[..nh * hd * 4]);
                                self.be
                                    .copy_d2h(
                                        hrow as *mut u8,
                                        self.ws_field0(o.qsa_qfull) + (b * stride) as u64 * 4,
                                        nh * 2 * hd * 4,
                                    )
                                    .map_err(|e| format!("d2h dump qf: {e}"))?;
                                qf[b * nh * 2 * hd * 4..][..nh * 2 * hd * 4].copy_from_slice(rowb);
                            }
                            let _ = self.be.free(hrow);
                            let ids = grab(m * width_cap * 4, self.qsa_ids_mt.get())?;
                            let kq = grab(n_kv * nkv * 128, qd.k_q)?;
                            let ks = grab(n_kv * nkv * 4 * 2, qd.k_s)?;
                            let vq = grab(n_kv * nkv * 128, qd.v_q)?;
                            let vs = grab(n_kv * nkv * 8 * 2, qd.v_s)?;
                            fn push_le(out: &mut Vec<u8>, bytes: &[u8]) {
                                out.extend_from_slice(bytes);
                            }
                            let mut out: Vec<u8> = Vec::with_capacity(64 + qn.len() + qf.len() + ids.len() + kq.len() + ks.len() + vq.len() + vs.len());
                            push_le(&mut out, b"HMRK");
                            push_le(&mut out, &1u32.to_le_bytes());
                            push_le(&mut out, &(pos0 as u32).to_le_bytes());
                            push_le(&mut out, &(m as u32).to_le_bytes());
                            push_le(&mut out, &(nkv as u32).to_le_bytes());
                            push_le(&mut out, &(hd as u32).to_le_bytes());
                            push_le(&mut out, &(group as u32).to_le_bytes());
                            push_le(&mut out, &(width_cap as u32).to_le_bytes());
                            push_le(&mut out, &(stride as u64).to_le_bytes());
                            push_le(&mut out, &scale.to_le_bytes());
                            for blob in [&qn, &qf, &ids, &kq, &ks, &vq, &vs] {
                                push_le(&mut out, &(blob.len() as u64).to_le_bytes());
                                push_le(&mut out, blob);
                            }
                            std::fs::write(&path, &out).map_err(|e| format!("write dump: {e}"))?;
                            eprintln!("[rk4-dump] wrote {path} ({} bytes)", out.len());
                        }
                    }
                    return Ok(());
                }
                self.be
                    .launch_wg(
                        "xmx_qsa_sparse_rk4",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                            KernelArg::Ptr(self.qsa_ids_mt.get()),
                            KernelArg::Ptr(qn0),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                            KernelArg::Ptr(qd.k_q),
                            KernelArg::Ptr(qd.k_s),
                            KernelArg::Ptr(qd.v_q),
                            KernelArg::Ptr(qd.v_s),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(width_cap as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(stride as u32),
                            KernelArg::Ptr(self.qsa_rk4_lut.get()),
                        ],
                        [(nkv * m) as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("xmx_qsa_sparse_rk4: {e}"))?;
                self.bar()?;
                return Ok(());
            }
            let grp8 = group == 8 && hd % 128 == 0;
            let (kname, gx) = if grp8 {
                ("hm_qsa_attn_v2_rk4_sel_grp8b", nkv)
            } else {
                ("hm_qsa_attn_v2_rk4_sel_mt", nh)
            };
            self.be
                .launch_wg(
                    kname,
                    &[
                        KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                        KernelArg::Ptr(self.qsa_ids_mt.get()),
                        KernelArg::Ptr(qn0),
                        KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                        KernelArg::Ptr(qd.k_q),
                        KernelArg::Ptr(qd.k_s),
                        KernelArg::Ptr(qd.v_q),
                        KernelArg::Ptr(qd.v_s),
                        KernelArg::U32(pos0 as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(width_cap as u32),
                        KernelArg::F32(scale),
                        KernelArg::U32(stride as u32),
                    ],
                    [gx as u32, m as u32, 1],
                    256,
                )
                .map_err(|e| format!("{kname}: {e}"))?;
            self.bar()?;
            return Ok(());
        }
        // Long-context sparse tokens (n_kv > width_cap) read bf16 K/V copies
        // and run the ESIMD DPAS attention kernel (~2.3x the f32 grouped
        // kernel); tokens still inside the top-k width keep the f32 grouped
        // kernel so short-context results stay bitwise identical.
        // `HAOMANA_QSA_SPARSE_XMX=0` falls back to the f32 kernel for all rows.
        let xmx_on = self.kv_quant == 0
            && group == 8
            && hd == 256
            && std::env::var("HAOMANA_QSA_SPARSE_XMX").ok().as_deref() != Some("0");
        if xmx_on {
            let qd0 = self.qsa_devs.borrow()[layer]
                .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
            self.ensure_qsa_kv16()?;
            let need = pos0 + m;
            let upto = self.qsa_kv16_upto.borrow()[layer];
            if upto < need {
                let qd = self.qsa_devs.borrow()[layer]
                    .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
                self.be
                    .launch_wg(
                        "hm_qsa_kv16_pack",
                        &[
                            KernelArg::Ptr(qd.k16),
                            KernelArg::Ptr(qd.v16),
                            KernelArg::Ptr(qd.k_cache),
                            KernelArg::Ptr(qd.v_cache),
                            KernelArg::U32(upto as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32((need - upto) as u32),
                        ],
                        [(need - upto) as u32, nkv as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_kv16_pack: {e}"))?;
                self.bar()?;
                self.qsa_kv16_upto.borrow_mut()[layer] = need;
            }
            // All rows of a sparse chunk run the bf16 kernel by default: even
            // the tokens inside the top-k width pass the sky530 plain/MTP gate
            // with bf16 K/V, and skipping the f32 split removes ~16 ms/layer
            // from the first chunk. `HAOMANA_QSA_SPARSE_XMX_DENSE=0` keeps the
            // f32 grouped kernel for the dense rows.
            let dense = if std::env::var("HAOMANA_QSA_SPARSE_XMX_DENSE").ok().as_deref() == Some("0") {
                width_cap.saturating_sub(pos0).min(m)
            } else {
                0
            };
            if dense > 0 {
                self.be
                    .launch_wg(
                        "hm_qsa_attn_v2_sel_grp8b",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                            KernelArg::Ptr(self.qsa_ids_mt.get()),
                            KernelArg::Ptr(qn0),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                            KernelArg::Ptr(qd0.k_cache),
                            KernelArg::Ptr(qd0.v_cache),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(width_cap as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(stride as u32),
                        ],
                        [nkv as u32, dense as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_attn_v2_sel_grp8b: {e}"))?;
            }
            let ns = m - dense;
            if ns > 0 {
                let qd = self.qsa_devs.borrow()[layer]
                    .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
                let off_f = dense * stride;
                self.be
                    .launch_wg(
                        "xmx_qsa_sparse16",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_attn) + off_f as u64 * 4),
                            KernelArg::Ptr(self.qsa_ids_mt.get() + (dense * width_cap) as u64 * 4),
                            KernelArg::Ptr(qn0 + off_f as u64 * 4),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull) + off_f as u64 * 4),
                            KernelArg::Ptr(qd.k16),
                            KernelArg::Ptr(qd.v16),
                            KernelArg::U32((pos0 + dense) as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(width_cap as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(stride as u32),
                        ],
                        [(nkv * ns) as u32, 1, 1],
                        32,
                    )
                    .map_err(|e| format!("xmx_qsa_sparse16: {e}"))?;
            }
            self.bar()?;
            return Ok(());
        }
        let grp = std::env::var("HAOMANA_QSA_ATTN_GRP").unwrap_or_default();
        let (name, grid_x) = match grp.as_str() {
            "0" | "false" => ("hm_qsa_attn_v2_sel_mt", nh),
            "4" if group % 4 == 0 && hd % 128 == 0 => {
                ("hm_qsa_attn_v2_sel_grp", nkv * (group / 4))
            }
            "4" => ("hm_qsa_attn_v2_sel_mt", nh),
            "8" if group == 8 && hd % 128 == 0 => ("hm_qsa_attn_v2_sel_grp8", nkv),
            _ if group == 8 && hd % 128 == 0 => ("hm_qsa_attn_v2_sel_grp8b", nkv),
            _ if group % 4 == 0 && hd % 128 == 0 => {
                ("hm_qsa_attn_v2_sel_grp", nkv * (group / 4))
            }
            _ => ("hm_qsa_attn_v2_sel_mt", nh),
        };
        self.be
            .launch_wg(
                name,
                &[
                    KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                    KernelArg::Ptr(self.qsa_ids_mt.get()),
                    KernelArg::Ptr(qn0),
                    KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                    KernelArg::Ptr(qd.k_cache),
                    KernelArg::Ptr(qd.v_cache),
                    KernelArg::U32(pos0 as u32),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(group as u32),
                    KernelArg::U32(width_cap as u32),
                    KernelArg::F32(scale),
                    KernelArg::U32(stride as u32),
                ],
                [grid_x as u32, m as u32, 1],
                256,
            )
            .map_err(|e| format!("{name}: {e}"))?;
        self.bar()?;
        Ok(())
    }

    /// Batched QSA layer: projections for all tokens in one pass (K/V/raw write
    /// straight into consecutive cache slots), then norm/attention per token.
    fn qsa_layer_mt(&self, layer: usize, pos0: usize, wsbs: &[Ws]) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let idim = cfg.idx_dim;
        if nkv == 0 || idim == 0 {
            return Err(format!("qsa L{layer}: zero geometry"));
        }
        let (q_w, k_w, v_w, _o_w, iq_w, ik_w) = match self.layers[layer].attn {
            AttnW::Qsa { q, k, v, o, iq, ik } => (q, k, v, o, iq, ik),
            _ => return Err(format!("qsa_layer_mt called on recurrent layer {layer}")),
        };
        let qd = self.qsa_devs.borrow()[layer]
            .ok_or_else(|| format!("L{layer}: missing QSA device state"))?;
        let m = wsbs.len();
        let slot_f = nkv * hd;
        let stride = self.ws_off.total;
        let o = &self.ws_off;
        let mixed0 = self.ws_field0(o.mixed);
        self.launch_gemv_mt(q_w.ty, self.ws_field0(o.qsa_qfull), mixed0, &q_w, 0, 0.0, m, stride, stride)?;
        if self.kv_quant == 0 {
            self.launch_gemv_mt(
                k_w.ty,
                qd.k_cache + (pos0 * slot_f) as u64 * 4,
                mixed0,
                &k_w,
                0,
                0.0,
                m,
                stride,
                slot_f,
            )?;
            self.launch_gemv_mt(
                v_w.ty,
                qd.v_cache + (pos0 * slot_f) as u64 * 4,
                mixed0,
                &v_w,
                0,
                0.0,
                m,
                stride,
                slot_f,
            )?;
        } else {
            // Quantized KV: project into per-slot f32 scratch, then quantise per
            // token in qsa_post_proj.
            self.launch_gemv_mt(k_w.ty, self.ws_field0(o.qsa_kf), mixed0, &k_w, 0, 0.0, m, stride, stride)?;
            self.launch_gemv_mt(v_w.ty, self.ws_field0(o.qsa_vf), mixed0, &v_w, 0, 0.0, m, stride, stride)?;
        }
        // BF16 indexer q/k projections: the grouped BF16 GEMM handles both
        // matrices over the whole chunk in one launch each (the per-4-token
        // batch loop cost 2 x m/4 launches per QSA layer).
        if !self.quiet.get()
            && m >= 8
            && iq_w.ty == 30
            && ik_w.ty == 30
            && iq_w.k % 32 == 0
            && ik_w.k % 32 == 0
            && stride % 4 == 0
            && idim % 4 == 0
        {
            self.launch_gemv_mt(
                iq_w.ty,
                self.ws_field0(o.qsa_iq),
                mixed0,
                &iq_w,
                0,
                0.0,
                m,
                stride,
                stride,
            )?;
            self.launch_gemv_mt(
                ik_w.ty,
                self.ws_field0(o.qsa_ikf),
                mixed0,
                &ik_w,
                0,
                0.0,
                m,
                stride,
                stride,
            )?;
        } else {
            let layer_desc = self.prefill_qsa_desc.get()
                + (layer * 2 * self.buf_rows.get() * std::mem::size_of::<BatchDesc>()) as u64;
            let mut g = 0usize;
            while g < m {
                let mm = (m - g).min(4);
                let desc_buf = layer_desc + (g * 2 * std::mem::size_of::<BatchDesc>()) as u64;
                let mut ys = [0u64; 8];
                for b in 0..mm {
                    ys[2 * b] = self.ws_field0(o.qsa_iq) + ((g + b) * stride) as u64 * 4;
                    ys[2 * b + 1] = self.ws_field0(o.qsa_ikf) + ((g + b) * stride) as u64 * 4;
                }
                for b in mm..4 {
                    ys[2 * b] = ys[0];
                    ys[2 * b + 1] = ys[1];
                }
                let mut tys = [0u32; 8];
                let mut ns = [0u32; 8];
                for b in 0..mm {
                    tys[2 * b] = iq_w.ty;
                    ns[2 * b] = iq_w.n as u32;
                    tys[2 * b + 1] = ik_w.ty;
                    ns[2 * b + 1] = ik_w.n as u32;
                }
                self.launch_hm_batch_dyn(desc_buf, &ys, 2 * mm, &tys[..2 * mm], &ns[..2 * mm], self.prefill_qsa_ok.get())?;
                g += mm;
            }
        }
        self.bar()?;
        // Compress the raw indexer keys of the chunk (f32 per-slot scratch ->
        // bf16 raw_cache rows at pos0..pos0+m).
        self.be
            .launch_wg(
                "hm_qsa_raw_bf16",
                &[
                    KernelArg::Ptr(qd.raw_cache + (pos0 * idim) as u64 * 2),
                    KernelArg::Ptr(self.ws_field0(o.qsa_ikf)),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(idim as u32),
                    KernelArg::U32(idim as u32),
                    KernelArg::U32(stride as u32),
                ],
                [(idim.div_ceil(256)) as u32, m as u32, 1],
                256,
            )
            .map_err(|e| format!("hm_qsa_raw_bf16 (mt): {e}"))?;
        self.bar()?;
        self.pts(layer * PTS_PER_LAYER + 13);
        let cfg = &self.model.cfg;
        let width_cap = cfg.idx_top_k + cfg.idx_block - 1;
        let old_attn = std::env::var_os("HAOMANA_QSA_ATTN_OLD").is_some();
        let attn_mt_off = matches!(
            std::env::var("HAOMANA_QSA_ATTN_MT").as_deref(),
            Ok("0") | Ok("false")
        );
        // Prefill chunks (m > 4, all cells attended, f32 KV): batch the norm+RoPE
        // per token, then run one attention launch for all tokens (grid [nh, m])
        // and one multi-token O-projection launch (weights shared across tokens).
        let quant_batch = true; // f32, rk4v4, int8 and k8v4 all batch now
        let use_mt_attn =
            m > 4 && quant_batch && !old_attn && !attn_mt_off && width_cap >= pos0 + m;
        // Chunks that reach past the top-k width keep the batched path: one
        // norm/RoPE launch, one indexer-score launch, one host round trip for
        // the whole score matrix and one gathered attention launch.
        let sparse_mt_off = matches!(
            std::env::var("HAOMANA_QSA_SPARSE_MT").as_deref(),
            Ok("0") | Ok("false")
        );
        let use_sparse_mt = !use_mt_attn
            && !sparse_mt_off
            && m >= 2
            && quant_batch
            && !old_attn
            && self.qsa_width_cap > 0
            && self.qsa_width_cap <= QSA_SPARSE_MAXSEL
            && pos0 + m > width_cap;
        // HAOMANA_QSA_SPARSE_OPROJ=token runs the O projection token by token on
        // the decode GEMV kernel (the per-token path's arithmetic) for
        // bit-exact A/B; the default shares the weights across the chunk.
        let sparse_oproj_mt = !matches!(
            std::env::var("HAOMANA_QSA_SPARSE_OPROJ").as_deref(),
            Ok("token") | Ok("0") | Ok("false")
        );
        if use_sparse_mt {
            let n = cfg.hidden_size;
            self.qsa_sparse_mt(layer, pos0, &wsbs)?;
            self.pts(layer * PTS_PER_LAYER + 15);
            let o_w2 = match self.layers[layer].attn {
                AttnW::Qsa { o, .. } => o,
                _ => return Err(format!("qsa_layer_mt called on recurrent layer {layer}")),
            };
            if sparse_oproj_mt {
                // One multi-token launch: the O-projection weights are read once
                // for the whole chunk (as on the all-cells path).
                self.launch_gemv_mt(
                    o_w2.ty,
                    self.ws_field0(o.block_out),
                    self.ws_field0(o.qsa_attn),
                    &o_w2,
                    1,
                    0.0,
                    m,
                    stride,
                    stride,
                )?;
                self.bar()?;
            } else {
                for ws in wsbs.iter() {
                    if self.gemv_v2_active(&o_w2) {
                        self.enqueue_gemv_flags(&o_w2, ws.qsa_attn, ws.block_out, 1)?;
                    } else {
                        self.enqueue_gemv(&o_w2, ws.qsa_attn, ws.block_out)?;
                        self.be
                            .launch(
                                "hm_bf16_round",
                                &[KernelArg::Ptr(ws.block_out), KernelArg::U32(n as u32)],
                                [wg(n), 1, 1],
                            )
                            .map_err(|e| format!("hm_bf16_round block_out: {e}"))?;
                    }
                    self.bar()?;
                }
            }
        } else if use_mt_attn {
            if self.kv_quant == 3 || self.kv_quant == 1 || self.kv_quant == 2 {
                // Batched quantised prefill: norm+RoPE K/Q/IQ (+pool), encode
                // K/V rows into the quantised cache (rk4v4 also rotates Q).
                let rblk = cfg.idx_block.max(1);
                let ikh = cfg.idx_heads;
                let jobs = (nkv + cfg.n_head + ikh + 1) as u32;
                self.be
                    .launch_wg(
                        "hm_qsa_norm_rope_mt_q",
                        &[
                            KernelArg::Ptr(self.rope_tab),
                            KernelArg::Ptr(self.ws_field0(o.qsa_kf)),
                            KernelArg::Ptr(qd.k_norm),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qn)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                            KernelArg::Ptr(qd.q_norm),
                            KernelArg::Ptr(self.ws_field0(o.qsa_iq)),
                            KernelArg::Ptr(qd.iq_norm),
                            KernelArg::Ptr(qd.dead),
                            KernelArg::Ptr(self.ws_field0(o.qsa_ikf)),
                            KernelArg::Ptr(qd.ik_norm),
                            KernelArg::Ptr(self.rope_inv),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(cfg.n_head as u32),
                            KernelArg::U32(ikh as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(idim as u32),
                            KernelArg::U32(cfg.n_rot as u32),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::F32(cfg.rms_eps),
                            KernelArg::Ptr(qd.pooled),
                            KernelArg::Ptr(qd.raw_cache),
                            KernelArg::U32(rblk as u32),
                            KernelArg::U32(stride as u32),
                        ],
                        [jobs, m as u32, 1],
                        64,
                    )
                    .map_err(|e| format!("hm_qsa_norm_rope_mt_q: {e}"))?;
                self.bar()?;
                if self.kv_quant != 3 {
                    self.be
                        .launch_wg(
                            "hm_qsa_kv_quant_q8_mt",
                            &[
                                KernelArg::Ptr(self.ws_field0(o.qsa_kf)),
                                KernelArg::Ptr(self.ws_field0(o.qsa_vf)),
                                KernelArg::Ptr(qd.k_q),
                                KernelArg::Ptr(qd.k_s),
                                KernelArg::Ptr(qd.v_q),
                                KernelArg::Ptr(qd.v_s),
                                KernelArg::U32(nkv as u32),
                                KernelArg::U32(hd as u32),
                                KernelArg::U32(pos0 as u32),
                                KernelArg::U32(self.kv_quant as u32),
                                KernelArg::U32(stride as u32),
                            ],
                            [nkv as u32, m as u32, 1],
                            256,
                        )
                        .map_err(|e| format!("hm_qsa_kv_quant_q8_mt: {e}"))?;
                    self.bar()?;
                } else {
                self.be
                    .launch_wg(
                        "hm_qsa_kv_quant_rk4_mt",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_kf)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_vf)),
                            KernelArg::Ptr(qd.k_q),
                            KernelArg::Ptr(qd.k_s),
                            KernelArg::Ptr(qd.v_q),
                            KernelArg::Ptr(qd.v_s),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(stride as u32),
                            KernelArg::U32(stride as u32),
                        ],
                        [nkv as u32, m as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_kv_quant_rk4_mt: {e}"))?;
                self.be
                    .launch_wg(
                        "hm_qsa_q_rot_rk4_mt",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_qn)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qn)),
                            KernelArg::U32(cfg.n_head as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(stride as u32),
                        ],
                        [cfg.n_head as u32, m as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_q_rot_rk4_mt: {e}"))?;
                self.bar()?;
                }
            } else {
                for (b, ws) in wsbs.iter().enumerate() {
                    self.qsa_norm_rope_dev(layer, pos0 + b, ws)?;
                }
                self.bar()?;
            }
            self.pts(layer * PTS_PER_LAYER + 14);
            let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
            let group = cfg.n_head / cfg.n_head_kv;
            if self.kv_quant == 3 {
                self.be
                    .launch_wg(
                        "hm_qsa_attn_v2_rk4_mt",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qn)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                            KernelArg::Ptr(qd.k_q),
                            KernelArg::Ptr(qd.k_s),
                            KernelArg::Ptr(qd.v_q),
                            KernelArg::Ptr(qd.v_s),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(cfg.n_head_kv as u32),
                            KernelArg::U32(cfg.head_dim as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(stride as u32),
                        ],
                        [cfg.n_head as u32, m as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_attn_v2_rk4_mt: {e}"))?;
            } else if self.kv_quant == 1 || self.kv_quant == 2 {
                self.be
                    .launch_wg(
                        "hm_qsa_attn_v2_q8_mt",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                            KernelArg::Ptr(self.qsa_ids_mt.get()),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qn)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                            KernelArg::Ptr(qd.k_q),
                            KernelArg::Ptr(qd.k_s),
                            KernelArg::Ptr(qd.v_q),
                            KernelArg::Ptr(qd.v_s),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(cfg.n_head_kv as u32),
                            KernelArg::U32(cfg.head_dim as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(self.qsa_width_cap as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(stride as u32),
                            KernelArg::U32(self.kv_quant as u32),
                            KernelArg::U32(0),
                        ],
                        [cfg.n_head as u32, m as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_attn_v2_q8_mt: {e}"))?;
            } else {
                self.be
                    .launch_wg(
                        "hm_qsa_attn_v2_mt",
                        &[
                            KernelArg::Ptr(self.ws_field0(o.qsa_attn)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qn)),
                            KernelArg::Ptr(self.ws_field0(o.qsa_qfull)),
                            KernelArg::Ptr(qd.k_cache),
                            KernelArg::Ptr(qd.v_cache),
                            KernelArg::U32(pos0 as u32),
                            KernelArg::U32(cfg.n_head_kv as u32),
                            KernelArg::U32(cfg.head_dim as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(stride as u32),
                        ],
                        [cfg.n_head as u32, m as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("hm_qsa_attn_v2_mt: {e}"))?;
            }
            self.bar()?;
            self.pts(layer * PTS_PER_LAYER + 15);
            let o_w2 = match self.layers[layer].attn {
                AttnW::Qsa { o, .. } => o,
                _ => return Err(format!("qsa_layer_mt called on recurrent layer {layer}")),
            };
            self.launch_gemv_mt(
                o_w2.ty,
                self.ws_field0(o.block_out),
                self.ws_field0(o.qsa_attn),
                &o_w2,
                1,
                0.0,
                m,
                stride,
                stride,
            )?;
            self.bar()?;
        } else {
            for (b, ws) in wsbs.iter().enumerate() {
                self.qsa_post_proj(layer, pos0 + b, ws)?;
            }
        }
        self.pts(layer * PTS_PER_LAYER + 15);
        Ok(())
    }

    /// Router projection for a verify/prefill chunk (BF16 router via the same
    /// batch kernel as decode, 8 y pointers max -> dispatch in 4-token groups
    /// over the per-slot descriptor block). No trailing barrier: the caller
    /// orders it against the following D2H copy (verify) or shared GEMMs.
    fn moe_pre_router_mt(&self, layer: usize, m: usize) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let mw = self.layers[layer].moe;
        let n_exp = cfg.n_expert;
        let stride = self.ws_off.total;
        let o = &self.ws_off;
        // Large chunks route the BF16 router through the grouped BF16 GEMM
        // (one launch per layer instead of one batch launch per 4 tokens).
        if !self.quiet.get()
            && m >= 8
            && mw.router.ty == 30
            && mw.router.k % 32 == 0
            && stride % 4 == 0
        {
            return self.launch_gemv_mt(
                mw.router.ty,
                self.router_mt_dev.get(),
                self.ws_field0(o.mixed),
                &mw.router,
                0,
                0.0,
                m,
                stride,
                n_exp,
            );
        }
        // Small verify windows: one multi-token GEMV launch with K-split so
        // the 256-row BF16 router fills the GPU (the batch kernel used 8 WGs).
        if m <= 8 && self.sycl_dense {
            return self.launch_gemv_mt(
                mw.router.ty,
                self.router_mt_dev.get(),
                self.ws_field0(o.mixed),
                &mw.router,
                0,
                0.0,
                m,
                stride,
                n_exp,
            );
        }
        let layer_desc = self.prefill_router_desc.get()
            + (layer * self.buf_rows.get() * std::mem::size_of::<BatchDesc>()) as u64;
        let mut g = 0usize;
        while g < m {
            let mm = (m - g).min(8);
            let desc_buf = layer_desc + (g * std::mem::size_of::<BatchDesc>()) as u64;
            let mut ys = [0u64; 8];
            for b in 0..mm {
                ys[b] = self.router_mt_dev.get() + ((g + b) * n_exp) as u64 * 4;
            }
            for b in mm..8 {
                ys[b] = ys[0];
            }
            let tys = [mw.router.ty; 8];
            let ns = [mw.router.n as u32; 8];
            self.launch_hm_batch_dyn(desc_buf, &ys, mm, &tys[..mm], &ns[..mm], self.prefill_router_ok.get())?;
            g += mm;
        }
        Ok(())
    }

    /// Shared-expert gate/up projections for a verify/prefill chunk. They only
    /// depend on `mixed`, never on the routing, so the verify path launches
    /// them after the router D2H to overlap the host routing window.
    fn moe_shared_gu_mt(&self, layer: usize, m: usize) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let ff = cfg.moe_intermediate_size;
        let topk = cfg.n_expert_used;
        let mw = self.layers[layer].moe;
        let stride = self.ws_off.total;
        let o = &self.ws_off;
        let mixed0 = self.ws_field0(o.mixed);
        let gu_sg = self.wsb_base.get() + (o.gu + 2 * topk * ff) as u64 * 4;
        let gu_su = self.wsb_base.get() + (o.gu + (2 * topk + 1) * ff) as u64 * 4;
        let fuse_gu = self.sycl_dense
            && m <= 8
            && std::env::var("HAOMANA_GEMV_FUSE").ok().as_deref() != Some("0")
            && mw.gate.ty == 8
            && mw.up.ty == 8
            && mw.gate.k % 256 == 0
            && mw.up.k % 256 == 0
            && mw.gate.ptr != 0
            && mw.up.ptr != 0
            && (mixed0 & 15) == 0
            && (gu_sg & 15) == 0
            && (gu_su & 15) == 0
            && stride % 4 == 0;
        if fuse_gu {
            let ks0 = mt_ks(mw.gate.n, m);
            let ks1 = mt_ks(mw.up.n, m);
            let rg = mw.gate.n.div_ceil((32 / ks0) as usize)
                + mw.up.n.div_ceil((32 / ks1) as usize);
            let grid = (rg * m.div_ceil(4)).max(1) as u32;
            self.be
                .launch_wg(
                    "esimd_gemv_mt2",
                    &[
                        KernelArg::Ptr(mixed0),
                        KernelArg::Ptr(gu_sg),
                        KernelArg::Ptr(gu_su),
                        KernelArg::Ptr(mw.gate.ptr),
                        KernelArg::Ptr(mw.up.ptr),
                        KernelArg::U32(mw.gate.n as u32),
                        KernelArg::U32(mw.up.n as u32),
                        KernelArg::U32(mw.gate.k as u32),
                        KernelArg::U32(mw.up.k as u32),
                        KernelArg::U32(ks0),
                        KernelArg::U32(ks1),
                        KernelArg::U32(0),
                        KernelArg::F32(0.0),
                        KernelArg::U32(0),
                        KernelArg::F32(0.0),
                        KernelArg::U32(m as u32),
                        KernelArg::U32(stride as u32),
                        KernelArg::U32(stride as u32),
                    ],
                    [grid, 1, 1],
                    32,
                )
                .map_err(|e| format!("esimd_gemv_mt2 (shared gu): {e}"))?;
        } else {
            self.launch_gemv_mt(mw.gate.ty, gu_sg, mixed0, &mw.gate, 0, 0.0, m, stride, stride)?;
            self.launch_gemv_mt(mw.up.ty, gu_su, mixed0, &mw.up, 0, 0.0, m, stride, stride)?;
        }
        self.bar()?;
        Ok(())
    }

    /// Batched MoE dense projections: router logits and shared gate/up for all
    /// tokens in one launch each (routed experts are resolved per token after).
    fn moe_pre_mt(&self, layer: usize, m: usize) -> Result<(), String> {
        // BF16 router via the same batch kernel as decode (8 y pointers max ->
        // dispatch in 4-token groups over the per-slot descriptor block).
        self.moe_pre_router_mt(layer, m)?;
        self.moe_shared_gu_mt(layer, m)
    }

    fn prefill_chunk(&self, s: &mut Session, chunk: &[i32]) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let pos0 = s.pos;
        let m = chunk.len();
        if m >= 128
            && !self.quiet.get()
            && self.stream_vram.get() == 0
            && std::env::var_os("HAOMANA_XMX_STREAM").map_or(true, |v| v != "0")
        {
            if let Err(e) = self.stream_alloc() {
                eprintln!("[gpu] stream banks unavailable ({e}); using cache path");
            }
        }
        self.pf_recency.borrow_mut().reset(m);
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let hc_dim = hc * n;
        let stats_on = !self.quiet.get() && self.perf.enabled;
        let tok_start = Instant::now();
        let (launch0, barrier0) = self.be.launch_counters();
        if stats_on {
            self.perf.tok_hits.set(0);
            self.perf.tok_misses.set(0);
            self.perf.tok_miss_bytes.set(0);
            self.perf.tok_stage_ns.set(0);
            self.perf.tok_h2d_ns.set(0);
            self.perf.tok_cpu_ns.set(0);
        }
        if pos0 + m > self.qsa_max_ctx {
            return Err(format!(
                "QSA: position {} exceeds device KV cache capacity {}",
                pos0 + m - 1,
                self.qsa_max_ctx
            ));
        }
        self.ensure_qsa_kv_capacity(pos0 + m)?;
        self.prefill_bufs_alloc(m)?;
        self.ple_prefetch_chunk(s, pos0, chunk);
        let moe_prof_on = std::env::var_os("HAOMANA_MOE_PROF").is_some();
        if moe_prof_on {
            moe_prof_reset();
            pref_prof_reset();
        }
        let ts_on = std::env::var_os("HAOMANA_PREFILL_TS").is_some();
        if ts_on {
            PREFILL_TS.with(|c| c.set(0));
        }
        let chunk_t0 = Instant::now();
        let fresh_session = s.pos == 0 || s.gpu_tag != self.state_tag;
        if fresh_session {
            if let Some(d) = &self.dflash {
                d.reset_state();
            }
        }
        self.ensure_device_state(s)?;
        let wsbs: Vec<Ws> = (0..m).map(|b| self.ws_view(b)).collect();
        let emb_w = Weight::new(&self.model.g, "token_embd.weight")?;
        for &token in chunk.iter() {
            if token < 0 || token as usize >= emb_w.nrows {
                return Err(format!("token {token} outside vocab {}", emb_w.nrows));
            }
        }
        // Stage the hc-replicated embedding rows in the pinned PLE staging
        // buffer (free until the PLE layer) in batches of prefill_batch/hc
        // tokens: dequantise in parallel into pinned memory, then DMA each
        // row from pinned (the old per-token pageable copy + 4096 heap Vecs
        // cost 98-130 ms per chunk).
        {
            use rayon::prelude::*;
            let stage = self.pinned_ple_mt.get();
            let batch = (self.buf_rows.get().max(1) / hc.max(1)).max(1);
            let mut b0 = 0usize;
            while b0 < m {
                let bn = (m - b0).min(batch);
                let bad = std::sync::atomic::AtomicBool::new(false);
                (0..bn).into_par_iter().for_each(|j| {
                    let token = chunk[b0 + j] as usize;
                    let row = unsafe {
                        std::slice::from_raw_parts_mut(
                            (stage + ((j * hc_dim) as u64) * 4) as *mut f32,
                            hc_dim,
                        )
                    };
                    let mut emb = vec![0f32; n];
                    if emb_w.dequant_row(token, &mut emb).is_err() {
                        bad.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    round_bf16_inplace(&mut emb);
                    for c in 0..hc {
                        row[c * n..(c + 1) * n].copy_from_slice(&emb);
                    }
                });
                if bad.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err("embedding dequant failed".to_string());
                }
                for j in 0..bn {
                    let src = (stage + ((j * hc_dim) as u64) * 4) as *const u8;
                    self.be
                        .copy_h2d_async(wsbs[b0 + j].r, src, hc_dim * 4)
                        .map_err(|e| format!("upload r (slot {}): {e}", b0 + j))?;
                }
                b0 += bn;
                // The host rewrites the shared pinned staging buffer (next
                // batch, or the PLE layer later): wait for these DMAs.
                self.be.sync_inner().map_err(|e| e.to_string())?;
            }
        }
        self.bar()?;
        if moe_prof_on {
            pref_prof(8, chunk_t0.elapsed().as_nanos() as u64);
        }
        if self.mtp.is_some() && self.dflash.is_none() {
            self.mtp_prefill_begin(fresh_session, pos0, chunk[0])?;
        }
        let admits: Vec<Cell<usize>> = (0..m).map(|_| Cell::new(self.admit_max)).collect();
        let trace_on = !self.quiet.get() && self.route_trace.borrow().is_some();
        if trace_on {
            let mut br = self.batch_routes.borrow_mut();
            br.clear();
            for _ in 0..m {
                br.push(Vec::new());
            }
        }
        self.batch_mode.set(true);
        let state_len = (cfg.ple_conv_kernel.max(1) - 1).max(1) * cfg.ple_dilation;
        let mut pending_write = false;
        for layer in 0..cfg.n_layer {
            self.pts(layer * PTS_PER_LAYER);
            // Start staging this layer's experts on the copy engine right
            // away: the background worker's host copy + DMA then overlaps the
            // previous layer's queued MoE kernels and this layer's dense /
            // attention kernels instead of blocking the main thread.
            if self.stream_eligible(layer, m) && !self.stream_routed_mode(m) {
                self.stream_prefetch_start(layer)?;
            }
            if self.stream_routed_mode(m) {
                if layer > 0 {
                    self.stream_spec_prepare(layer)?;
                }
                if layer + 1 < cfg.n_layer {
                    self.stream_spec_start(layer + 1, m)?;
                }
            }
            if let Some(d) = &self.dflash {
                if d.capture_tap_enabled(layer) {
                    if pending_write {
                        for ws in wsbs.iter() {
                            self.gr_write_dev(ws)?;
                        }
                        pending_write = false;
                    }
                    self.bar()?;
                    d.capture_tap_copies(&self.be, layer, &wsbs, m)?;
                    // Order the D2H tap copy before the next layer's kernels
                    // (copy and compute engines may otherwise overlap and read
                    // a rewritten `r` stream -> nondeterministic drafts).
                    self.bar()?;
                }
            }
            if cfg.ple_layer == Some(layer) {
                if pending_write {
                    for ws in wsbs.iter() {
                        self.gr_write_dev(ws)?;
                    }
                    pending_write = false;
                }
                let tp = Instant::now();
                self.pts(layer * PTS_PER_LAYER + 18);
                let ple_mt = !matches!(
                    std::env::var("HAOMANA_PLE_MT").as_deref(),
                    Ok("0") | Ok("false")
                );
                if ple_mt {
                    let mut prow: Vec<Vec<usize>> = Vec::with_capacity(m);
                    for b in 0..m {
                        let p = pos0 + b;
                        let t0 = chunk[b];
                        let p1 = chunk_token_at(s, chunk, pos0, p as isize - 1);
                        let p2 = chunk_token_at(s, chunk, pos0, p as isize - 2);
                        prow.push(self.ple_rows_for(t0, p1, p2));
                    }
                    self.ple_update_mt(&wsbs, s.ple_head, &prow)?;
                } else {
                    for b in 0..m {
                        let p = pos0 + b;
                        let t0 = chunk[b];
                        let p1 = chunk_token_at(s, chunk, pos0, p as isize - 1);
                        let p2 = chunk_token_at(s, chunk, pos0, p as isize - 2);
                        let head = (s.ple_head + b) % state_len;
                        self.ple_update_ws(&wsbs[b], t0, p1, p2, head, b, true)?;
                    }
                }
                self.pts(layer * PTS_PER_LAYER + 19);
                if moe_prof_on {
                    pref_prof(7, tp.elapsed().as_nanos() as u64);
                }
            }
            let tp = Instant::now();
            self.gr_read_mt(layer, false, pending_write, &wsbs)?;
            pending_write = false;
            self.pts(layer * PTS_PER_LAYER + 1);
            if moe_prof_on {
                pref_prof(0, tp.elapsed().as_nanos() as u64);
            }
            let tp = Instant::now();
            if cfg.recurrent_layers[layer] {
                self.gdn_layer_mt(layer, &wsbs)?;
                if moe_prof_on {
                    pref_prof(1, tp.elapsed().as_nanos() as u64);
                }
            } else {
                self.qsa_layer_mt(layer, pos0, &wsbs)?;
                if moe_prof_on {
                    pref_prof(2, tp.elapsed().as_nanos() as u64);
                }
            }
            self.pts(layer * PTS_PER_LAYER + 2);
            pending_write = true;
            let tp = Instant::now();
            self.gr_read_mt(layer, true, pending_write, &wsbs)?;
            self.pts(layer * PTS_PER_LAYER + 3);
            if moe_prof_on {
                pref_prof(3, tp.elapsed().as_nanos() as u64);
            }
            let tp = Instant::now();
            // Prefill router/shared overlap: launch only the router here, then
            // let moe_layer_mt put the shared gate/up on the queue after the
            // router D2H timestamp so the GPU computes the shared expert while
            // the host routes the chunk (same defer_shared path as verify).
            // Measured (6500 MiB): f400 7.8K prefill 9.87 -> 9.51 s (chunks
            // 4096/3741, ABBA 2/2); single 530-token chunk is +0.03 s slower
            // (host routing is shorter than the shared GEMM there), so only
            // chunks >= 1024 tokens take the overlap path.
            // `HAOMANA_PFILL_ROUTER_OVERLAP=0` disables it entirely.
            let pf_overlap = m >= 1024
                && std::env::var("HAOMANA_PFILL_ROUTER_OVERLAP").ok().as_deref() != Some("0");
            if pf_overlap {
                self.moe_pre_router_mt(layer, m)?;
                self.bar()?;
            } else {
                self.moe_pre_mt(layer, m)?;
            }
            self.pts(layer * PTS_PER_LAYER + 4);
            if moe_prof_on {
                pref_prof(4, tp.elapsed().as_nanos() as u64);
            }
            // Large-chunk MoE: the layer's expert slices are already being
            // staged by the background worker started at the top of the loop;
            // `moe_layer_stream_mt` joins it and waits for the DMA.
            let tp = Instant::now();
            // Hide the staging copy of the previous layer's admitted experts in
            // this layer's dense + router GPU window.
            self.stage_pump_copy(PUMP_MAX)?;
            self.pts(layer * PTS_PER_LAYER + 5);
            if moe_prof_on {
                pref_prof(5, tp.elapsed().as_nanos() as u64);
            }
            if std::env::var_os("HAOMANA_MOE_LEGACY").is_some() {
                for b in 0..m {
                    self.batch_route_slot.set(b);
                    self.moe_layer_dev_post(layer, &wsbs[b], &admits[b], false)?;
                }
                self.pts(layer * PTS_PER_LAYER + 12);
            } else {
                let tp = Instant::now();
                self.moe_layer_mt(layer, &wsbs, &admits, true, pf_overlap)?;
                if moe_prof_on {
                    pref_prof(6, tp.elapsed().as_nanos() as u64);
                }
            }
            pending_write = true;
        }
        let chunk_layers_ms = chunk_t0.elapsed().as_secs_f64() * 1e3;
        let last = &wsbs[m - 1];
        if self.mtp.is_some() && self.dflash.is_none() {
            // MTP prefill needs every slot's final residual, not just the last.
            for b in 0..m {
                self.gr_write_dev(&wsbs[b])?;
            }
            self.gr_read_out_last(last, false)?;
        } else {
            self.gr_read_out_last(last, pending_write)?;
        }
        self.enqueue_head(last.mixed, self.ws.logits)?;
        self.bar()?;
        if self.mtp.is_some() && self.dflash.is_none() {
            self.mtp_prefill_after(pos0, chunk, &wsbs)?;
        }
        self.be
            .copy_d2h_async(self.pinned_logits as *mut u8, self.ws.logits, cfg.vocab_size * 4)
            .map_err(|e| format!("copy logits: {e}"))?;
        self.be
            .copy_d2h_async(self.pinned_r as *mut u8, last.r, hc_dim * 4)
            .map_err(|e| format!("copy final r: {e}"))?;
        self.flush_staging()?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        self.stage_wait()?;
        self.batch_mode.set(false);
        if let Some(d) = &self.dflash {
            d.finish_taps(m)?;
            d.inject_last_taps(self, pos0, m)?;
        }
        let logits =
            unsafe { std::slice::from_raw_parts(self.pinned_logits as *const f32, cfg.vocab_size) }.to_vec();
        let r_final = unsafe { std::slice::from_raw_parts(self.pinned_r as *const f32, hc_dim) }.to_vec();
        if trace_on {
            let routes = self.batch_routes.borrow();
            if let Some(f) = self.route_trace.borrow_mut().as_mut() {
                for r in routes.iter() {
                    let _ = f.write_all(r);
                }
            }
        }
        s.tokens.extend_from_slice(chunk);
        s.pos = pos0 + m;
        s.last_token = Some(chunk[m - 1]);
        s.last_r = r_final;
        if cfg.ple_layer.is_some() {
            s.ple_head = (s.ple_head + m) % state_len;
        }
        if !self.quiet.get() && self.cpu_expert {
            for _ in 0..m {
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
                self.maybe_decay_freq(ntok);
            }
        }
        if ts_on {
            PREFILL_TS.with(|c| c.set(usize::MAX));
            let n = cfg.n_layer * PTS_PER_LAYER;
            let ts = unsafe { std::slice::from_raw_parts(self.pinned_seq as *const u64, n) };
            let mut d = [0f64; 12];
            for l in 0..cfg.n_layer {
                let b = l * PTS_PER_LAYER;
                for k in 0..12 {
                    let a = ts[b + k];
                    let bv = ts[b + k + 1];
                    d[k] += (bv.wrapping_sub(a)) as f64 * 0.0515 / 1000.0;
                }
            }
            let sub = |a: usize, bb: usize| (ts[bb].wrapping_sub(ts[a])) as f64 * 0.0515 / 1000.0;
            let (mut gp, mut gr, mut go, mut qp, mut qa, mut qo) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            let (mut qn_pre, mut qn_att) = (0f64, 0f64);
            let (mut gr_norm, mut gr_dn, mut gr_up) = (0f64, 0f64, 0f64);
            let (mut gnorm, mut gdn, mut gup, mut g2norm, mut g2dn, mut g2up, mut ple) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            for l in 0..cfg.n_layer {
                let b = l * PTS_PER_LAYER;
                ple += sub(b + 18, b + 19);
                // attn gr_read would be b0->b1 but ple (layer 1) sits between;
                // gr1 sub-phases are measured from the gr_read_mt marks.
                if cfg.recurrent_layers[l] {
                    gp += sub(b + 1, b + 13);
                    gr += sub(b + 13, b + 14);
                    go += sub(b + 14, b + 2);
                } else {
                    qp += sub(b + 1, b + 13);
                    qa += sub(b + 13, b + 15);
                    qn_pre += sub(b + 13, b + 14);
                    qn_att += sub(b + 14, b + 15);
                    go += sub(b + 15, b + 2);
                }
                // gr2 sub-phases (marks +2 -> +16 norm, +16 -> +17 down/inject, +17 -> +3 up)
                gr_norm += sub(b + 2, b + 16);
                gr_dn += sub(b + 16, b + 17);
                gr_up += sub(b + 17, b + 3);
            }
            // gr2 sub-phases (layer L): gr2 spans b2->b3; gr1 g3 is not marked separately.
            let _ = (gnorm, gdn, gup, g2norm, g2dn, g2up);
            eprintln!(
                "[prefill-gpu] m={m} gr1+ple={:.1} att={:.1} gr2={:.1} pre={:.1} pump={:.1} sync={:.1} routeh={:.1} jobprep={:.1} gu={:.1} act={:.1} down={:.1} cpu+comb={:.1} ms | ple={:.1} gdn[proj={:.1} recur={:.1} out={:.1}] qsa[proj={:.1} norm+sel={:.1} attn={:.1} o={:.1}] gr2[norm={:.1} dn+inj={:.1} up={:.1}]",
                d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11],
                ple, gp, gr, go, qp, qn_pre, qn_att, qo, gr_norm, gr_dn, gr_up
            );
        }
        if moe_prof_on {
            eprintln!(
                "[prefill-prof] m={m} layers={:.2}ms total={:.2}ms ({:.2} ms/tok)",
                chunk_layers_ms,
                tok_start.elapsed().as_secs_f64() * 1e3,
                tok_start.elapsed().as_secs_f64() * 1e3 / m.max(1) as f64
            );
            pref_prof_print();
            moe_prof_print();
        }
        if stats_on {
            let dt_ns = tok_start.elapsed().as_nanos() as u64;
            let (l1, b1) = self.be.launch_counters();
            let p = &self.perf;
            p.tokens.set(p.tokens.get() + m as u64);
            p.sum_hits.set(p.sum_hits.get() + p.tok_hits.get());
            p.sum_misses.set(p.sum_misses.get() + p.tok_misses.get());
            p.sum_miss_bytes.set(p.sum_miss_bytes.get() + p.tok_miss_bytes.get());
            p.sum_stage_ns.set(p.sum_stage_ns.get() + p.tok_stage_ns.get());
            p.sum_h2d_ns.set(p.sum_h2d_ns.get() + p.tok_h2d_ns.get());
            p.sum_cpu_ns.set(p.sum_cpu_ns.get() + p.tok_cpu_ns.get());
            p.sum_token_ns.set(p.sum_token_ns.get() + dt_ns);
            p.sum_launches.set(p.sum_launches.get() + (l1 - launch0));
            p.sum_barriers.set(p.sum_barriers.get() + (b1 - barrier0));
            p.token_index.set(p.token_index.get() + m as u64);
        }
        if !self.quiet.get() {
            let ntok = self.token_count.get();
            if ntok % 64 == 0 {
                mem_prof("decode");
            }
        }
        Ok(logits)
    }

    /// Prefill a token sequence, processing chunks of up to PREFILL_MAX_BATCH
    /// tokens with multi-token GEMV kernels; returns the logits of the last
    /// token. `HAOMANA_PREFILL_BATCH=1` (or HAOMANA_TRACE=1) falls back to
    /// the single-token path.
    pub fn prefill_tokens(&self, s: &mut Session, tokens: &[i32]) -> Result<Vec<f32>, String> {
        let _op = self.op_begin();
        // New session (position 0): give back any QSA KV capacity that a
        // previous long prompt grew, so its VRAM returns to the expert pool
        // instead of slowing every later request in this worker process.
        if s.pos == 0 && self.qsa_kv_ctx.get() > self.qsa_kv_base {
            if let Err(e) = self.shrink_qsa_kv_capacity(self.qsa_kv_base) {
                eprintln!("[gpu] QSA KV shrink skipped: {e}");
            }
        }
        if tokens.is_empty() {
            return Err("prefill_tokens: empty token list".into());
        }
        let trace = std::env::var_os("HAOMANA_TRACE").is_some();
        let mut batch = self.prefill_batch;
        if batch <= 1 || trace || tokens.len() == 1 {
            let mut logits = Vec::new();
            for &t in tokens {
                logits = self.forward_token(s, t)?;
            }
            return Ok(logits);
        }
        let mut last = Vec::new();
        let mut off = 0;
        while off < tokens.len() {
            let m = batch.min(tokens.len() - off);
            last = self.prefill_chunk(s, &tokens[off..off + m])?;
            off += m;
        }
        mem_prof("prefill done");
        // Release the streaming MoE staging banks once the prompt is processed
        // (decode does not use them): frees ~0.87 GiB VRAM + ~0.87 GiB pinned
        // host memory for long-context decode. HAOMANA_STREAM_KEEP=1 keeps
        // them for back-to-back prompts.
        if !env_on("HAOMANA_STREAM_KEEP") && self.stream_vram.get() != 0 {
            let _ = self.be.sync_inner();
            self.stream_free();
        }
        // Release the batched-prefill buffers (arena, staging mirrors, score
        // and job buffers) after prefill. With a drafter loaded the verify
        // windows only need a 16-row buffer set, so the full 4096-row set is
        // still released and the small verify set is allocated instead: the
        // remaining ~700 MiB become expert-cache slots for decode. The full
        // set is rebuilt lazily by prefill_bufs_alloc on the next prefill.
        if self.wsb_base.get() != 0 {
            let _ = self.be.sync_inner();
            self.prefill_bufs_free();
            mem_prof("prefill free");
            if self.wsb_base.get() == 0 && (self.mtp.is_some() || self.dflash.is_some()) {
                let small = self.verify_bufs_alloc()?;
                let cur = self.reclaim_bytes.get();
                self.reclaim_bytes.set(cur.saturating_sub(small));
            }
        }
        // Grow the expert cache into whatever VRAM was just released (stream
        // banks always; prefill buffers when no drafter keeps the arena).
        self.grow_cache_pool_from_reclaim();
        // Working-set trimming moved to the background idle trimmer started by
        // HAOMANA_TRIM_WS=1 (HAOMANA_TRIM_IDLE_MS, default 3000 ms), so an
        // active request never pays the ~1.6 s trim cost.
        Ok(last)
    }

    // ------------------------------------------------------------- forward

    pub fn forward_token(&self, s: &mut Session, token: i32) -> Result<Vec<f32>, String> {
        let _op = self.op_begin();
        let cfg = &self.model.cfg;
        let pos = s.pos;
        // Single-token decode: switch the backend to the in-order compute list
        // when available (HAOMANA_INORDER=1); the driver then orders commands
        // and `bar()` becomes a no-op. Restored before returning so prefill and
        // MTP verify (which overlap independent kernels) keep the relaxed list.
        let ino = !self.cmd_ino_null();
        if ino {
            self.be.set_inorder(true);
        }
        let res = self.forward_token_inner(s, token);
        if ino {
            self.be.set_inorder(false);
        }
        res
    }

    fn forward_token_inner(&self, s: &mut Session, token: i32) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let pos = s.pos;
        // New session (position 0): shrink grown QSA KV capacity back to the
        // load-time baseline and return its VRAM to the expert cache pool.
        if pos == 0 && self.qsa_kv_ctx.get() > self.qsa_kv_base {
            if let Err(e) = self.shrink_qsa_kv_capacity(self.qsa_kv_base) {
                eprintln!("[gpu] QSA KV shrink skipped: {e}");
            }
        }
        self.ensure_qsa_kv_capacity(pos + 1)?;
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
        if cfg.ple_layer.is_some() {
            let l = s.tokens.len();
            let p1 = if l >= 1 { s.tokens[l - 1] } else { -1 };
            let p2 = if l >= 2 { s.tokens[l - 2] } else { -1 };
            self.ple_prefetch_entries(&[(token, p1, p2)]);
        }
        emb_w.dequant_row(token as usize, &mut emb)?;
        round_bf16_inplace(&mut emb);
        let mut r_host = vec![0f32; hc_dim];
        for c in 0..hc {
            r_host[c * n..(c + 1) * n].copy_from_slice(&emb);
        }

        // (re)initialise device-side recurrent state for a fresh session
        if s.gpu_tag != self.state_tag || pos == 0 {
            if let Some(d) = &self.dflash {
                d.reset_state();
            }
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
            if let Some(d) = &self.dflash {
                if d.capture_tap_enabled(layer) {
                    if pending_write {
                        self.gr_write_dev(&self.ws)?;
                        pending_write = false;
                    }
                    self.bar()?;
                    d.capture_tap_single(&self.be, layer, self.ws.r)?;
                    self.bar()?;
                }
            }
            if cfg.ple_layer == Some(layer) {
                if pending_write {
                    self.gr_write_dev(&self.ws)?;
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
            if fine && layer == fine_layer() {
                FINE.with(|c| c.set(0));
            }
            self.gr_read_dev(&self.ws, layer, false, fuse_ok && pending_write)?;
            pending_write = false;
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
            if cfg.recurrent_layers[layer] {
                if prof {
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    t_gr += t.elapsed().as_secs_f64();
                }
                let t = Instant::now();
                self.gdn_layer_dev(layer, &self.ws)?;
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
                self.gr_write_dev(&self.ws)?;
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
            self.gr_read_dev(&self.ws, layer, true, fuse_ok && pending_write)?;
            pending_write = false;
            if seg_ts { self.seq_mark(seq_idx)?; }
            seq_idx += 1;
            if prof {
                self.be.sync_inner().map_err(|e| e.to_string())?;
                t_gr += t_gr2.elapsed().as_secs_f64();
            }
            let t = Instant::now();
            self.moe_layer_dev(layer)?;
            if fine && layer == fine_layer() {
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
                self.gr_write_dev(&self.ws)?;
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
        self.enqueue_head(self.ws.mixed, self.ws.logits)?;
        self.bar()?;
        if seg_ts { self.seq_mark(seq_idx)?; }
        seq_idx += 1;
        self.be
            .copy_d2h_async(self.pinned_logits as *mut u8, self.ws.logits, cfg.vocab_size * 4)
            .map_err(|e| format!("copy logits: {e}"))?;
        self.be
            .copy_d2h_async(self.pinned_r as *mut u8, self.ws.r, hc_dim * 4)
            .map_err(|e| format!("copy final r: {e}"))?;
        // Adaptive cross-layer exchange: hot non-residents move in at token
        // boundaries (queued on pending_staging, flushed with the rest below).
        if !quiet && self.cpu_expert {
            let _ = self.adaptive_swap(self.token_count.get() + 1);
        }
        // P2: stage any experts admitted this token that have not been flushed yet.
        self.flush_staging()?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        self.stage_wait()?;
        if let Some(d) = &self.dflash {
            d.finish_taps(1)?;
            d.inject_last_taps(self, pos, 1)?;
        }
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
            if std::env::var_os("HAOMANA_SEG_LAYERS").is_some() && pos % 16 == 5 {
                for l in 0..cfg.n_layer {
                    let b = 1 + l * per;
                    let d = |i: usize| (ts[b + i] as f64 - ts[b + i - 1] as f64) * 0.0515;
                    eprintln!(
                        "[seg-l] pos={pos} L{l} gr1={:.1} att={:.1} grw1={:.1} gr2={:.1} moe={:.1} grw2={:.1}",
                        d(0), d(1), d(2), d(3), d(4), d(5)
                    );
                }
            }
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
            self.maybe_decay_freq(ntok);
        }
        s.tokens.push(token);
        s.pos = pos + 1;
        // gr_write already rounds every r element to bf16, same as the CPU reference tail.
        s.last_r = r_final;
        Ok(logits)
    }
}
