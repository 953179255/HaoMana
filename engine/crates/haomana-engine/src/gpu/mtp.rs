//! MTP (multi-token prediction) draft layer + speculative verify/rollback.
//!
//! Cell i pairs the main model's final hyper-connection residual R_i with the
//! token at position i+1 at RoPE position i, and predicts the token at i+2.
//! Its own residual feeds the next draft step. Dense attention over the
//! layer's own K/V cells; all 256 routed experts stay resident in VRAM.
//!
//! The verify window runs through the main model's layer-major batched path.
//! Per-prefix snapshots of the GDN conv/ssm state and the PLE ring are copied
//! device-to-device while the window is processed so a rejected suffix can be
//! rolled back exactly (QSA caches are simply overwritten on replay). Draft
//! quality only affects the acceptance rate: every emitted token is decided by
//! the main model's verify logits.

use super::*;
use std::path::{Path, PathBuf};

pub(crate) const MTP_PIN_SLOTS: usize = 5;
// Pinned embedding slots = max(MTP_PIN_SLOTS, prefill_batch) so a full prompt
// chunk can stage each row's embedding without overwriting an in-flight H2D copy.

#[allow(dead_code)]
pub(crate) struct MtpDev {
    pub(super) n: usize,
    pub(super) hc: usize,
    pub(super) hc_dim: usize,
    pub(super) lr: usize,
    pub(super) nh: usize,
    pub(super) nkv: usize,
    pub(super) hd: usize,
    pub(super) n_rot: usize,
    pub(super) topk: usize,
    pub(super) n_expert: usize,
    pub(super) ff: usize,
    pub(super) vocab: usize,
    pub(super) max_ctx: usize,
    pub(super) max_drafts: usize,
    pub(super) eps: f32,

    // dense weights
    pub(super) fc_embedding: DevWeight,
    pub(super) fc_hidden: DevWeight,
    pub(super) pre_norm_emb: u64,
    pub(super) pre_norm_hid: u64,
    pub(super) attn_hc_norm: u64,
    pub(super) attn_hc_down: DevWeight,
    pub(super) attn_hc_up: DevWeight,
    pub(super) attn_hc_inject: DevWeight,
    pub(super) mlp_hc_norm: u64,
    pub(super) mlp_hc_down: DevWeight,
    pub(super) mlp_hc_up: DevWeight,
    pub(super) mlp_hc_inject: DevWeight,
    pub(super) mixer_hc_norm: u64,
    pub(super) mixer_hc_down: DevWeight,
    pub(super) mixer_hc_up: DevWeight,
    pub(super) q_proj: DevWeight,
    pub(super) k_proj: DevWeight,
    pub(super) v_proj: DevWeight,
    pub(super) o_proj: DevWeight,
    pub(super) q_norm: u64,
    pub(super) k_norm: u64,
    pub(super) router: DevWeight,
    pub(super) shared_gate: DevWeight,
    pub(super) shared_up: DevWeight,
    pub(super) shared_down: DevWeight,
    pub(super) gil: u64,
    // routed experts: one contiguous blob array [gate | up | down] per expert
    pub(super) experts: u64,
    pub(super) blob_bytes: usize,
    pub(super) gu_row_bytes: usize,
    pub(super) d_row_bytes: usize,

    // activation workspace / batch descriptors
    pub(super) ws: Ws,
    pub(super) batch_attn_hc: BatchRef,
    pub(super) batch_mlp_hc: BatchRef,
    pub(super) batch_mixer: BatchRef,
    pub(super) emb: u64,
    pub(super) en: u64,
    pub(super) enq: u64,
    pub(super) e2: u64,
    pub(super) hn: u64,
    pub(super) hnq: u64,
    pub(super) h2: u64,
    // K/V cache [kv_ctx][nkv*hd] (lazily grown up to max_ctx)
    pub(super) k_cache: Cell<u64>,
    pub(super) v_cache: Cell<u64>,
    // rk4v4 draft KV cache (kv_quant == 3): packed K/V codes + fp16 scales,
    // plus f32 projection scratch rows fed to the encoder.
    pub(super) kv_quant: u8,
    pub(super) k_q: Cell<u64>,
    pub(super) k_s: Cell<u64>,
    pub(super) v_q: Cell<u64>,
    pub(super) v_s: Cell<u64>,
    pub(super) kf: u64,
    pub(super) vf: u64,
    pub(super) kv_ctx: Cell<usize>,
    // logits for the verify window (MTP_MAX_ROWS rows) and draft head
    pub(super) verify_logits: u64,
    pub(super) arg_ids: u64,
    /// Split-argmax partials: [MTP_MAX_ROWS][32] (f32 val + u32 idx).
    pub(super) arg_part: u64,
    // main residual at the current MTP cursor (device copy)
    pub(super) spec_r: u64,
    // prefill carry: residual of the last prompt token of the previous chunk
    pub(super) deferred_r: u64,
    pub(super) carry_cell: Cell<usize>,
    // rollback snapshots
    pub(super) snap_buf: u64,
    pub(super) snap_slot_bytes: usize,
    pub(super) snap_layer: Vec<(usize, usize, usize, usize)>,
    pub(super) snap_copies: Vec<(u64, usize, usize)>,
    pub(super) snap_ple_off: usize,
    pub(super) snap_ple_bytes: usize,
    // pinned host staging
    pub(super) pinned_emb: u64,
    pub(super) emb_slots: usize,
    pub(super) pinned_router: u64,
    pub(super) pinned_bases: u64,
    pub(super) pinned_weights: u64,
    pub(super) pinned_ids: u64,
    // runtime state
    pub(super) snap_active: Cell<usize>,
    pub(super) started: Cell<bool>,
    pub(super) cursor: Cell<usize>,
    pub(super) first_cell: Cell<usize>,
    pub(super) loaded_bytes: usize,
}

pub struct SpecStepOut {
    /// Tokens accepted this round (starting with the pending token) in order.
    pub emitted: Vec<i32>,
    /// Next pending token (verify argmax at the accepted row).
    pub next_token: i32,
}

fn align256(v: usize) -> usize {
    (v + 255) & !255usize
}

fn truthy(v: &str) -> bool {
    !matches!(v.trim(), "0" | "false" | "off" | "")
}

pub fn default_mtp_dir(trunk: &Path) -> PathBuf {
    trunk
        .parent()
        .map(|p| p.join("mtp-rt"))
        .unwrap_or_else(|| PathBuf::from("mtp-rt"))
}

pub(crate) fn env_drafts() -> usize {
    // Default 1 draft (2-token verify window). P0 re-scan (2026-12-21, post
    // IQ4_XS LUT fix, 6500 MiB): sky530 512 tok drafts=1 19.85 ms/tok vs
    // drafts=2 21.54 (plain 17.6); the second draft costs +17.7 ms/round for
    // +0.667 tok (26.6 ms/tok marginal). f400 7.8K: drafts=1 40.9 vs
    // drafts=2 41.3 ms/tok (tie). `HAOMANA_MTP_DRAFTS=2/3` restores more.
    std::env::var("HAOMANA_MTP_DRAFTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, MTP_MAX_ROWS - 1)
}

/// Resolve the draft directory from the environment (`HAOMANA_MTP=1` /
/// `HAOMANA_MTP_DIR=...`); `HAOMANA_MTP=0` disables.
pub(crate) fn resolve_mtp_dir_env(trunk: &Path) -> Option<PathBuf> {
    if let Ok(v) = std::env::var("HAOMANA_MTP") {
        if !truthy(&v) {
            return None;
        }
    }
    if let Ok(d) = std::env::var("HAOMANA_MTP_DIR") {
        let d = d.trim();
        if !d.is_empty() {
            return Some(PathBuf::from(d));
        }
    }
    match std::env::var("HAOMANA_MTP") {
        Ok(v) if truthy(&v) => Some(default_mtp_dir(trunk)),
        _ => None,
    }
}

struct DenseEntry {
    kind: String,
    rows: usize,
    cols: usize,
    off: usize,
    bytes: usize,
}

struct DenseFile {
    map: HashMap<String, DenseEntry>,
    /// Read per tensor on demand instead of loading dense.bin (~375 MiB) into
    /// a private buffer: keeps the load-time private footprint small.
    file: std::sync::Mutex<std::fs::File>,
    len: usize,
}

impl DenseFile {
    fn open(dir: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(dir.join("dense.txt"))
            .map_err(|e| format!("read dense.txt: {e}"))?;
        let mut map = HashMap::new();
        for line in txt.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 6 {
                return Err(format!("dense.txt: bad line {line:?}"));
            }
            let rows: usize = f[2].parse().map_err(|_| format!("dense.txt rows: {line:?}"))?;
            let cols: usize = f[3].parse().map_err(|_| format!("dense.txt cols: {line:?}"))?;
            let off: usize = f[4].parse().map_err(|_| format!("dense.txt off: {line:?}"))?;
            let bytes: usize = f[5].parse().map_err(|_| format!("dense.txt bytes: {line:?}"))?;
            map.insert(
                f[0].to_string(),
                DenseEntry { kind: f[1].to_string(), rows, cols, off, bytes },
            );
        }
        let file = std::fs::File::open(dir.join("dense.bin")).map_err(|e| format!("open dense.bin: {e}"))?;
        let len = file.metadata().map_err(|e| format!("stat dense.bin: {e}"))?.len() as usize;
        Ok(DenseFile { map, file: std::sync::Mutex::new(file), len })
    }

    fn slice(&self, name: &str) -> Result<(&DenseEntry, Vec<u8>), String> {
        let e = self.map.get(name).ok_or_else(|| format!("dense.bin missing tensor {name}"))?;
        if e.off + e.bytes > self.len {
            return Err(format!("dense.bin short for {name}"));
        }
        let mut buf = vec![0u8; e.bytes];
        let mut f = self.file.lock().map_err(|_| "dense.bin lock poisoned".to_string())?;
        use std::io::{Read, Seek, SeekFrom};
        f.seek(SeekFrom::Start(e.off as u64)).map_err(|e| format!("seek dense.bin {name}: {e}"))?;
        f.read_exact(&mut buf).map_err(|e| format!("read dense.bin {name}: {e}"))?;
        Ok((e, buf))
    }

    fn upload_q8(
        &self,
        be: &L0Backend,
        name: &str,
        rows_exp: usize,
        cols_exp: usize,
        acc: &mut usize,
    ) -> Result<DevWeight, String> {
        let (e, raw) = self.slice(name)?;
        if e.kind != "q8_0" || e.rows != rows_exp || e.cols != cols_exp || cols_exp % 32 != 0 {
            return Err(format!("{name}: expected q8_0 {rows_exp}x{cols_exp}, got {} {}x{}", e.kind, e.rows, e.cols));
        }
        let row_bytes = (cols_exp / 32) * 34;
        if raw.len() != rows_exp * row_bytes {
            return Err(format!("{name}: q8_0 bytes {} != {}", raw.len(), rows_exp * row_bytes));
        }
        let ptr = be.alloc_device(raw.len().max(1)).map_err(|e| format!("alloc {name}: {e}"))?;
        be.copy_h2d(ptr, raw.as_ptr(), raw.len()).map_err(|e| format!("h2d {name}: {e}"))?;
        *acc += raw.len();
        Ok(DevWeight { ptr, ty: 8, k: cols_exp, n: rows_exp, row_bytes, xmx_ptr: 0 })
    }

    fn upload_bf16(
        &self,
        be: &L0Backend,
        name: &str,
        rows_exp: usize,
        cols_exp: usize,
        acc: &mut usize,
    ) -> Result<DevWeight, String> {
        let (e, raw) = self.slice(name)?;
        if e.kind != "bf16" || e.rows != rows_exp || e.cols != cols_exp {
            return Err(format!("{name}: expected bf16 {rows_exp}x{cols_exp}, got {} {}x{}", e.kind, e.rows, e.cols));
        }
        let row_bytes = cols_exp * 2;
        if raw.len() != rows_exp * row_bytes {
            return Err(format!("{name}: bf16 bytes {} != {}", raw.len(), rows_exp * row_bytes));
        }
        let ptr = be.alloc_device(raw.len().max(1)).map_err(|e| format!("alloc {name}: {e}"))?;
        be.copy_h2d(ptr, raw.as_ptr(), raw.len()).map_err(|e| format!("h2d {name}: {e}"))?;
        *acc += raw.len();
        Ok(DevWeight { ptr, ty: 30, k: cols_exp, n: rows_exp, row_bytes, xmx_ptr: 0 })
    }

    fn upload_f32(&self, be: &L0Backend, name: &str, len_exp: usize, acc: &mut usize) -> Result<u64, String> {
        let (e, raw) = self.slice(name)?;
        if e.kind != "f32" || e.rows * e.cols != len_exp {
            return Err(format!("{name}: expected f32 {len_exp}, got {} {}x{}", e.kind, e.rows, e.cols));
        }
        if raw.len() != len_exp * 4 {
            return Err(format!("{name}: f32 bytes {} != {}", raw.len(), len_exp * 4));
        }
        let v: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ptr = upload_f32_vec(be, &v)?;
        *acc += len_exp * 4;
        Ok(ptr)
    }

    fn upload_bf16_as_f32(&self, be: &L0Backend, name: &str, len_exp: usize, acc: &mut usize) -> Result<u64, String> {
        let (e, raw) = self.slice(name)?;
        if e.kind != "bf16" || e.rows * e.cols != len_exp {
            return Err(format!("{name}: expected bf16 {len_exp}, got {} {}x{}", e.kind, e.rows, e.cols));
        }
        if raw.len() != len_exp * 2 {
            return Err(format!("{name}: bf16 bytes {} != {}", raw.len(), len_exp * 2));
        }
        let v: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
            .collect();
        let ptr = upload_f32_vec(be, &v)?;
        *acc += len_exp * 4;
        Ok(ptr)
    }
}

struct Arena<'a> {
    be: &'a L0Backend,
    bytes: usize,
}

impl<'a> Arena<'a> {
    fn f(&mut self, count: usize, what: &str) -> Result<u64, String> {
        let b = count.max(1) * 4;
        let p = self.be.alloc_device(b).map_err(|e| format!("alloc mtp ws {what}: {e}"))?;
        self.bytes += b;
        Ok(p)
    }
    fn raw(&mut self, b: usize, what: &str) -> Result<u64, String> {
        let b = b.max(1);
        let p = self.be.alloc_device(b).map_err(|e| format!("alloc mtp {what} ({b} B): {e}"))?;
        self.bytes += b;
        Ok(p)
    }
}

pub(super) fn load_mtp(
    be: &L0Backend,
    cfg: &crate::ModelConfig,
    max_ctx: usize,
    max_drafts: usize,
    prefill_slots: usize,
    layers: &[LayerW],
    ple_ring: u64,
    rope_inv: u64,
    dir: &Path,
    kv_quant: u8,
) -> Result<(MtpDev, usize), String> {
    let n = cfg.hidden_size;
    let hc = cfg.hc;
    let hc_dim = hc * n;
    let lr = cfg.hc_lr;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let n_rot = cfg.n_rot;
    let topk = cfg.n_expert_used;
    let n_expert = cfg.n_expert;
    let ff = cfg.moe_intermediate_size;
    let vocab = cfg.vocab_size;

    let dense = DenseFile::open(dir)?;
    let mut bytes_used = 0usize;
    let mut ar = Arena { be, bytes: 0 };

    let fc_embedding = dense.upload_q8(be, "fc_embedding.weight", n, n, &mut bytes_used)?;
    let fc_hidden = dense.upload_q8(be, "fc_hidden.weight", n, n, &mut bytes_used)?;
    let pre_norm_emb = dense.upload_f32(be, "pre_fc_norm_embedding.weight", n, &mut bytes_used)?;
    let pre_norm_hid = dense.upload_f32(be, "pre_fc_norm_hidden.weight", hc_dim, &mut bytes_used)?;
    let attn_hc_norm = dense.upload_f32(be, "attn_hyper_connection.hc_norm.weight", hc_dim, &mut bytes_used)?;
    let attn_hc_down =
        dense.upload_bf16(be, "attn_hyper_connection.input_mix_weight_down.weight", lr, hc_dim, &mut bytes_used)?;
    let attn_hc_up =
        dense.upload_bf16(be, "attn_hyper_connection.input_mix_weight_up.weight", hc_dim, lr, &mut bytes_used)?;
    let attn_hc_inject =
        dense.upload_bf16(be, "attn_hyper_connection.block_inject_weight.weight", hc, hc_dim, &mut bytes_used)?;
    let mlp_hc_norm = dense.upload_f32(be, "mlp_hyper_connection.hc_norm.weight", hc_dim, &mut bytes_used)?;
    let mlp_hc_down =
        dense.upload_bf16(be, "mlp_hyper_connection.input_mix_weight_down.weight", lr, hc_dim, &mut bytes_used)?;
    let mlp_hc_up =
        dense.upload_bf16(be, "mlp_hyper_connection.input_mix_weight_up.weight", hc_dim, lr, &mut bytes_used)?;
    let mlp_hc_inject =
        dense.upload_bf16(be, "mlp_hyper_connection.block_inject_weight.weight", hc, hc_dim, &mut bytes_used)?;
    let mixer_hc_norm = dense.upload_f32(be, "hyper_connection_mixer.hc_norm.weight", hc_dim, &mut bytes_used)?;
    let mixer_hc_down = dense.upload_bf16(
        be,
        "hyper_connection_mixer.input_mix_weight_down.weight",
        lr,
        hc_dim,
        &mut bytes_used,
    )?;
    let mixer_hc_up = dense.upload_bf16(
        be,
        "hyper_connection_mixer.input_mix_weight_up.weight",
        hc_dim,
        lr,
        &mut bytes_used,
    )?;
    let q_proj = dense.upload_q8(be, "self_attn.q_proj.weight", nh * 2 * hd, n, &mut bytes_used)?;
    let k_proj = dense.upload_q8(be, "self_attn.k_proj.weight", nkv * hd, n, &mut bytes_used)?;
    let v_proj = dense.upload_q8(be, "self_attn.v_proj.weight", nkv * hd, n, &mut bytes_used)?;
    let o_proj = dense.upload_q8(be, "self_attn.o_proj.weight", n, nh * hd, &mut bytes_used)?;
    let q_norm = dense.upload_f32(be, "self_attn.q_norm.weight", hd, &mut bytes_used)?;
    let k_norm = dense.upload_f32(be, "self_attn.k_norm.weight", hd, &mut bytes_used)?;
    let router = dense.upload_bf16(be, "mlp.gate.weight", n_expert, n, &mut bytes_used)?;
    let shared_gate = dense.upload_q8(be, "mlp.shared_expert.gate_proj.weight", ff, n, &mut bytes_used)?;
    let shared_up = dense.upload_q8(be, "mlp.shared_expert.up_proj.weight", ff, n, &mut bytes_used)?;
    let shared_down = dense.upload_q8(be, "mlp.shared_expert.down_proj.weight", n, ff, &mut bytes_used)?;
    let gil = dense.upload_bf16_as_f32(be, "mlp.shared_expert_gate.weight", n, &mut bytes_used)?;
    drop(dense);

    // Routed experts: native Q8_0 blobs [gate | up | down] per expert.
    let exp_txt = std::fs::read_to_string(dir.join("experts.txt")).map_err(|e| format!("read experts.txt: {e}"))?;
    let mut kv: HashMap<String, String> = HashMap::new();
    for line in exp_txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() == 2 {
            kv.insert(f[0].to_string(), f[1].to_string());
        }
    }
    let get = |k: &str| -> Result<&str, String> {
        kv.get(k).map(|s| s.as_str()).ok_or_else(|| format!("experts.txt missing {k}"))
    };
    if get("format")? != "native" {
        return Err(format!("experts.txt: unsupported format {}", get("format")?));
    }
    let gu_ty: u32 = get("gu_type")?.parse().map_err(|_| "experts.txt gu_type")?;
    let d_ty: u32 = get("d_type")?.parse().map_err(|_| "experts.txt d_type")?;
    let n_expert_f: usize = get("n_expert")?.parse().map_err(|_| "experts.txt n_expert")?;
    let n_embd_f: usize = get("n_embd")?.parse().map_err(|_| "experts.txt n_embd")?;
    let n_ff_f: usize = get("n_ff")?.parse().map_err(|_| "experts.txt n_ff")?;
    let blob_f: usize = get("blob_bytes")?.parse().map_err(|_| "experts.txt blob_bytes")?;
    if gu_ty != 8 || d_ty != 8 {
        return Err(format!("MTP experts require Q8_0, got gu_type={gu_ty} d_type={d_ty}"));
    }
    if n_expert_f != n_expert || n_embd_f != n || n_ff_f != ff {
        return Err(format!(
            "MTP experts geometry mismatch: {n_expert_f}x{n_embd_f}x{n_ff_f} vs {n_expert}x{n}x{ff}"
        ));
    }
    let gu_row_bytes = (n / 32) * 34;
    let d_row_bytes = (ff / 32) * 34;
    let blob_bytes = 2 * ff * gu_row_bytes + n * d_row_bytes;
    if blob_f != blob_bytes {
        return Err(format!("MTP experts blob_bytes {blob_f} != computed {blob_bytes}"));
    }
    // Stream experts.bin in 64 MiB chunks instead of reading the whole ~855 MiB
    // blob into a private buffer (cuts the load-time private footprint).
    let exp_bytes = n_expert * blob_bytes;
    let exp_file = std::fs::File::open(dir.join("experts.bin")).map_err(|e| format!("open experts.bin: {e}"))?;
    let exp_len = exp_file.metadata().map_err(|e| format!("stat experts.bin: {e}"))?.len() as usize;
    if exp_len != exp_bytes {
        return Err(format!("experts.bin size {} != {}", exp_len, exp_bytes));
    }
    let experts = ar.raw(exp_bytes, "experts")?;
    {
        use std::io::Read;
        let mut exp_file = exp_file;
        let mut buf = vec![0u8; 64 * 1024 * 1024];
        let mut off = 0usize;
        while off < exp_bytes {
            let n = (exp_bytes - off).min(buf.len());
            exp_file
                .read_exact(&mut buf[..n])
                .map_err(|e| format!("read experts.bin at {off}: {e}"))?;
            be.copy_h2d(experts + off as u64, buf.as_ptr(), n)
                .map_err(|e| format!("h2d mtp experts at {off}: {e}"))?;
            off += n;
        }
    }

    // Activation workspace.
    let emb = ar.f(n, "emb")?;
    let en = ar.f(n, "en")?;
    let enq = ar.f(n, "enq")?;
    let e2 = ar.f(n, "e2")?;
    let hn = ar.f(hc_dim, "hn")?;
    let hnq = ar.f(hc_dim, "hnq")?;
    let h2 = ar.f(hc_dim, "h2")?;
    let r = ar.f(hc_dim, "r")?;
    let xn = ar.f(hc_dim, "xn")?;
    let xq = ar.f(hc_dim, "xq")?;
    let lo = ar.f(lr, "lo")?;
    let inject = ar.f(hc, "inject")?;
    let mixed = ar.f(n, "mixed")?;
    let block_out = ar.f(n, "block_out")?;
    let router_buf = ar.f(n_expert, "router")?;
    let gu = ar.f((2 * topk + 2) * ff, "gu")?;
    let acts = ar.f((topk + 1) * ff, "acts")?;
    let downs = ar.f((topk + 1) * n, "downs")?;
    let weights = ar.f(topk, "weights")?;
    let g_gate = ar.f(1, "g_gate")?;
    let qfull = ar.f(nh * 2 * hd, "qfull")?;
    let qn = ar.f(nh * hd, "qn")?;
    let attn = ar.f(nh * hd, "attn")?;
    let qsa_logits = ar.f(nh * max_ctx, "qsa_logits")?;
    let bases = ar.raw(topk * 8, "bases")?;
    // Lazy MTP K/V: allocate a small initial capacity and grow on demand
    // (spec_begin/mtp_prefill_after call ensure_mtp_kv), so 128K context does
    // not reserve 537 MB up front.
    let mtp_kv_ctx = max_ctx.min(2048);
    let mut k_cache = 0u64;
    let mut v_cache = 0u64;
    let mut k_q_buf = 0u64;
    let mut k_s_buf = 0u64;
    let mut v_q_buf = 0u64;
    let mut v_s_buf = 0u64;
    let mut kf = 0u64;
    let mut vf = 0u64;
    if kv_quant == 3 {
        k_q_buf = ar.raw(mtp_kv_ctx * nkv * (hd / 2), "k_q")?;
        k_s_buf = ar.raw(mtp_kv_ctx * nkv * (hd / 64) * 2, "k_s")?;
        v_q_buf = ar.raw(mtp_kv_ctx * nkv * (hd / 2), "v_q")?;
        v_s_buf = ar.raw(mtp_kv_ctx * nkv * (hd / 32) * 2, "v_s")?;
        kf = ar.f(nkv * hd, "kf")?;
        vf = ar.f(nkv * hd, "vf")?;
    } else {
        k_cache = ar.raw(mtp_kv_ctx * nkv * hd * 4, "k_cache")?;
        v_cache = ar.raw(mtp_kv_ctx * nkv * hd * 4, "v_cache")?;
    }
    let verify_logits = ar.raw(MTP_MAX_ROWS * vocab * 4, "verify_logits")?;
    let arg_ids = ar.raw(MTP_MAX_ROWS * 4, "arg_ids")?;
    let arg_part = ar.raw(MTP_MAX_ROWS * 32 * 8, "arg_part")?;
    let spec_r = ar.f(hc_dim, "spec_r")?;
    let deferred_r = ar.f(hc_dim, "deferred_r")?;

    let ws = Ws {
        r,
        xn,
        xq,
        gate: 0,
        lo,
        inject,
        mixed,
        block_out,
        qkv: 0,
        z: 0,
        alpha: 0,
        beta_raw: 0,
        dec: 0,
        beta: 0,
        h: 0,
        gy: 0,
        router: router_buf,
        gu,
        acts,
        downs,
        weights,
        g_gate,
        logits: verify_logits,
        ple_emb: 0,
        ple_key: 0,
        ple_value: 0,
        ple_key_n: 0,
        ple_query_n: 0,
        ple_gated: 0,
        ple_normed: 0,
        ple_ring: 0,
        qsa_qfull: qfull,
        qsa_qn: qn,
        qsa_iq: 0,
        qsa_attn: attn,
        qsa_kf: 0,
        qsa_vf: 0,
        qsa_ikf: 0,
        qsa_scores: 0,
        qsa_logits,
        qsa_ids: 0,
        bases,
        cpu_partial: 0,
    };

    let inv_hc = 1.0f32 / hc as f32;
    let mut mk_batch = |descs: &[BatchDesc], max_n: usize| -> Result<BatchRef, String> {
        let desc_buf = upload_descs(be, descs)?;
        ar_bytes_add(&mut bytes_used, descs.len() * std::mem::size_of::<BatchDesc>());
        let ys: Vec<u64> = descs.iter().map(|d| d.y).collect();
        Ok(BatchRef::new(desc_buf, max_n, &ys))
    };
    let batch_attn_hc = mk_batch(
        &[
            desc_of(&attn_hc_down, ws.xq, ws.lo, 2, inv_hc, 0),
            desc_of(&attn_hc_inject, ws.xq, ws.inject, 1, 0.0, 0),
        ],
        256,
    )?;
    let batch_mlp_hc = mk_batch(
        &[
            desc_of(&mlp_hc_down, ws.xq, ws.lo, 2, inv_hc, 0),
            desc_of(&mlp_hc_inject, ws.xq, ws.inject, 1, 0.0, 0),
        ],
        256,
    )?;
    let batch_mixer = mk_batch(&[desc_of(&mixer_hc_down, ws.xq, ws.lo, 2, inv_hc, 0)], 256)?;

    // Pinned staging for embeddings (0..3 catch-up cells, 4 draft chain, and
    // one slot per token for prefill chunk catch-up).
    let emb_slots = MTP_PIN_SLOTS.max(prefill_slots.max(1));
    let pinned_emb = be
        .alloc_host_pinned(emb_slots * n * 4)
        .map_err(|e| format!("alloc pinned_emb: {e}"))?;
    let pinned_router = be.alloc_host_pinned(n_expert * 4).map_err(|e| format!("alloc pinned_router: {e}"))?;
    let pinned_bases = be.alloc_host_pinned(topk * 8).map_err(|e| format!("alloc pinned_bases: {e}"))?;
    let pinned_weights = be.alloc_host_pinned(topk * 4).map_err(|e| format!("alloc pinned_weights: {e}"))?;
    let pinned_ids = be.alloc_host_pinned(MTP_MAX_ROWS * 4).map_err(|e| format!("alloc pinned_ids: {e}"))?;

    // Rollback snapshots: per-prefix copy of all GDN conv/ssm state + PLE ring.
    let mut off = 0usize;
    let mut snap_layer: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(cfg.n_layer);
    let mut snap_copies: Vec<(u64, usize, usize)> = Vec::new();
    for layer in 0..cfg.n_layer {
        if let Some(gd) = layers[layer].gdn {
            let conv_bytes = (cfg.ssm_d_conv - 1) * cfg.ssm_conv_channels * 4;
            let state_bytes = cfg.ssm_v_heads * cfg.ssm_state * cfg.ssm_state * 4;
            let co = off;
            off = align256(off + conv_bytes);
            let so = off;
            off = align256(off + state_bytes);
            snap_layer.push((co, conv_bytes, so, state_bytes));
            snap_copies.push((gd.conv_state, co, conv_bytes));
            snap_copies.push((gd.state, so, state_bytes));
        } else {
            snap_layer.push((0, 0, 0, 0));
        }
    }
    let snap_ple_off = off;
    let snap_ple_bytes = (cfg.ple_conv_kernel.max(1) - 1) * cfg.ple_dilation * hc_dim * 4;
    if cfg.ple_layer.is_some() {
        off = align256(off + snap_ple_bytes);
        snap_copies.push((ple_ring, snap_ple_off, snap_ple_bytes));
    } else {
        off = align256(off);
    }
    let snap_slot_bytes = off.max(256);
    let snap_buf = ar.raw(snap_slot_bytes * max_drafts, "snapshots")?;

    bytes_used += ar.bytes;
    let dev = MtpDev {
        n,
        hc,
        hc_dim,
        lr,
        nh,
        nkv,
        hd,
        n_rot,
        topk,
        n_expert,
        ff,
        vocab,
        max_ctx,
        max_drafts,
        eps: cfg.rms_eps,
        fc_embedding,
        fc_hidden,
        pre_norm_emb,
        pre_norm_hid,
        attn_hc_norm,
        attn_hc_down,
        attn_hc_up,
        attn_hc_inject,
        mlp_hc_norm,
        mlp_hc_down,
        mlp_hc_up,
        mlp_hc_inject,
        mixer_hc_norm,
        mixer_hc_down,
        mixer_hc_up,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        q_norm,
        k_norm,
        router,
        shared_gate,
        shared_up,
        shared_down,
        gil,
        experts,
        blob_bytes,
        gu_row_bytes,
        d_row_bytes,
        ws,
        batch_attn_hc,
        batch_mlp_hc,
        batch_mixer,
        emb,
        en,
        enq,
        e2,
        hn,
        hnq,
        h2,
        k_cache: Cell::new(k_cache),
        v_cache: Cell::new(v_cache),
        kv_quant,
        k_q: Cell::new(k_q_buf),
        k_s: Cell::new(k_s_buf),
        v_q: Cell::new(v_q_buf),
        v_s: Cell::new(v_s_buf),
        kf,
        vf,
        kv_ctx: Cell::new(mtp_kv_ctx),
        verify_logits,
        arg_ids,
        arg_part,
        spec_r,
        deferred_r,
        carry_cell: Cell::new(usize::MAX),
        snap_buf,
        snap_slot_bytes,
        snap_layer,
        snap_copies,
        snap_ple_off,
        snap_ple_bytes,
        pinned_emb,
        emb_slots,
        pinned_router,
        pinned_bases,
        pinned_weights,
        pinned_ids,
        snap_active: Cell::new(0),
        started: Cell::new(false),
        cursor: Cell::new(0),
        first_cell: Cell::new(0),
        loaded_bytes: bytes_used,
    };
    let _ = rope_inv;
    Ok((dev, bytes_used))
}

fn ar_bytes_add(acc: &mut usize, v: usize) {
    *acc += v;
}

impl MtpDev {
    /// Free the MTP draft weights/scratch when only the verify-prefix buffers
    /// (snapshots + logits + argmax ids) are needed (DFlash2 drafting mode).
    pub(super) fn release_draft_weights(&mut self, be: &L0Backend) -> usize {
        let mut ptrs: Vec<u64> = Vec::new();
        let mut push_w = |w: &mut DevWeight, ptrs: &mut Vec<u64>| {
            if w.ptr != 0 {
                ptrs.push(w.ptr);
                w.ptr = 0;
            }
        };
        for w in [
            &mut self.fc_embedding, &mut self.fc_hidden,
            &mut self.attn_hc_down, &mut self.attn_hc_up, &mut self.attn_hc_inject,
            &mut self.mlp_hc_down, &mut self.mlp_hc_up, &mut self.mlp_hc_inject,
            &mut self.mixer_hc_down, &mut self.mixer_hc_up,
            &mut self.q_proj, &mut self.k_proj, &mut self.v_proj, &mut self.o_proj,
            &mut self.router, &mut self.shared_gate, &mut self.shared_up, &mut self.shared_down,
        ] {
            push_w(w, &mut ptrs);
        }
        if self.experts != 0 {
            ptrs.push(self.experts);
            self.experts = 0;
        }
        // ws activation scratch (keep verify_logits via arg_ids/snap_buf below)
        let ws_ptrs = [
            self.ws.r, self.ws.xn, self.ws.xq, self.ws.gate, self.ws.lo,
            self.ws.inject, self.ws.mixed, self.ws.block_out, self.ws.qkv, self.ws.z,
            self.ws.alpha, self.ws.beta_raw, self.ws.dec, self.ws.beta, self.ws.h,
            self.ws.gy, self.ws.router, self.ws.gu, self.ws.acts,
            self.ws.downs, self.ws.weights, self.ws.g_gate, self.ws.ple_emb, self.ws.ple_key,
            self.ws.ple_value, self.ws.ple_key_n, self.ws.ple_query_n, self.ws.ple_gated,
            self.ws.ple_normed, self.ws.ple_ring, self.ws.qsa_qfull, self.ws.qsa_qn,
            self.ws.qsa_iq, self.ws.qsa_attn, self.ws.qsa_scores, self.ws.qsa_logits,
            self.ws.qsa_ids, self.ws.bases, self.ws.cpu_partial,
            self.emb, self.en, self.enq, self.e2, self.hn, self.hnq, self.h2,
            self.k_cache.get(), self.v_cache.get(), self.spec_r, self.deferred_r,
            self.k_q.get(), self.k_s.get(), self.v_q.get(), self.v_s.get(), self.kf, self.vf,
        ];
        for p in ws_ptrs {
            if p != 0 && p != self.verify_logits && p != self.arg_ids && p != self.arg_part {
                ptrs.push(p);
            }
        }
        for p in [self.pinned_emb, self.pinned_router, self.pinned_bases, self.pinned_weights] {
            if p != 0 && p != self.pinned_ids {
                ptrs.push(p);
            }
        }
        ptrs.sort_unstable();
        ptrs.dedup();
        let mut freed = 0usize;
        // Estimate retained bytes: snapshots + verify logits + arg ids + pinned ids.
        let retained = self.snap_slot_bytes * self.max_drafts
            + MTP_MAX_ROWS * self.vocab * 4
            + MTP_MAX_ROWS * 4
            + MTP_MAX_ROWS * 4
            + 4 * 1024 * 1024;
        for p in ptrs {
            if be.free(p).is_ok() {
                freed += 1;
            }
        }
        if freed > 0 {
            self.loaded_bytes.saturating_sub(retained).min(self.loaded_bytes)
        } else {
            0
        }
    }
}

impl GpuModel {
    pub fn mtp_loaded(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn mtp_max_drafts(&self) -> usize {
        self.mtp.as_ref().map(|m| m.max_drafts).unwrap_or(0)
    }

    /// Reset the MTP draft state for a new generation starting after `s`'s
    /// current processed prefix.
    /// Grow the MTP draft K/V cache to at least `need` tokens (double each
    /// step up to `max_ctx`), copying the existing rows.
    pub(super) fn ensure_mtp_kv(&self, need: usize) -> Result<(), String> {
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        let old_cap = m.kv_ctx.get();
        if need <= old_cap {
            return Ok(());
        }
        if need > m.max_ctx {
            return Err(format!("MTP: position {} exceeds cache {}", need - 1, m.max_ctx));
        }
        let mut new_cap = old_cap.max(1);
        while new_cap < need {
            new_cap = (new_cap * 2).min(m.max_ctx);
            if new_cap >= need {
                break;
            }
        }
        if m.kv_quant == 3 {
            let nkv = m.nkv;
            let hd = m.hd;
            let code = nkv * (hd / 2);
            let ks = nkv * (hd / 64) * 2;
            let vs = nkv * (hd / 32) * 2;
            let total_tok = code * 2 + ks + vs;
            let growth = total_tok.saturating_mul(new_cap - old_cap);
            self.release_cache_pool_bytes(growth)?;
            let copy_grow = |old_ptr: u64, per_tok: usize, what: &str| -> Result<u64, String> {
                let old_b = old_cap * per_tok;
                let new_b = new_cap * per_tok;
                let np = self
                    .be
                    .alloc_device(new_b.max(1))
                    .map_err(|e| format!("grow mtp {what}: {e}"))?;
                if old_b > 0 && old_ptr != 0 {
                    self.be
                        .copy_d2d_async(np, old_ptr, old_b)
                        .map_err(|e| format!("grow copy mtp {what}: {e}"))?;
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    let _ = self.be.free(old_ptr);
                }
                Ok(np)
            };
            let nkq = copy_grow(m.k_q.get(), code, "k_q")?;
            let nks = copy_grow(m.k_s.get(), ks, "k_s")?;
            let nvq = copy_grow(m.v_q.get(), code, "v_q")?;
            let nvs = copy_grow(m.v_s.get(), vs, "v_s")?;
            m.k_q.set(nkq);
            m.k_s.set(nks);
            m.v_q.set(nvq);
            m.v_s.set(nvs);
            m.kv_ctx.set(new_cap);
            eprintln!("[mtp] KV cache grown {old_cap} -> {new_cap} tokens (rk4v4)");
            return Ok(());
        }
        let per_tok = m.nkv * m.hd * 4;
        let old_bytes = old_cap * per_tok;
        let new_bytes = new_cap * per_tok;
        // Keep the VRAM budget invariant: free expert-cache pool chunks for
        // the extra K/V space (same policy as the main QSA KV growth).
        let growth = 2usize.saturating_mul(per_tok).saturating_mul(new_cap - old_cap);
        self.release_cache_pool_bytes(growth)?;
        let old_k = m.k_cache.get();
        let old_v = m.v_cache.get();
        let nk = self.be.alloc_device(new_bytes).map_err(|e| format!("grow mtp k_cache: {e}"))?;
        let nv = self.be.alloc_device(new_bytes).map_err(|e| format!("grow mtp v_cache: {e}"))?;
        self.be.copy_d2d_async(nk, old_k, old_bytes).map_err(|e| e.to_string())?;
        self.be.copy_d2d_async(nv, old_v, old_bytes).map_err(|e| e.to_string())?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        let _ = self.be.free(old_k);
        let _ = self.be.free(old_v);
        m.k_cache.set(nk);
        m.v_cache.set(nv);
        m.kv_ctx.set(new_cap);
        eprintln!("[mtp] KV cache grown {old_cap} -> {new_cap} tokens");
        Ok(())
    }

    pub fn spec_begin(&self, s: &Session) -> Result<(), String> {
        let _op = self.op_begin();
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        self.ensure_mtp_kv(s.pos.max(1))?;
        if s.pos == 0 || s.last_r.len() != m.hc_dim {
            return Err(format!(
                "spec_begin: invalid session state (pos={}, last_r={})",
                s.pos,
                s.last_r.len()
            ));
        }
        if s.pos > m.max_ctx {
            return Err(format!("spec_begin: position {} exceeds MTP cache {}", s.pos, m.max_ctx));
        }
        let cursor = s.pos - 1;
        self.be
            .copy_h2d_async(m.spec_r, s.last_r.as_ptr() as *const u8, m.hc_dim * 4)
            .map_err(|e| format!("upload spec_r: {e}"))?;
        self.bar()?;
        m.cursor.set(cursor);
        m.first_cell.set(0);
        m.carry_cell.set(usize::MAX);
        m.started.set(true);
        Ok(())
    }

    /// Prefill hook (before the chunk layers): reset the draft K/V for a fresh
    /// session and complete the deferred cell from the previous chunk.
    pub(super) fn mtp_prefill_begin(&self, fresh_session: bool, pos0: usize, first_token: i32) -> Result<(), String> {
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        if fresh_session {
            m.first_cell.set(0);
            m.started.set(false);
            m.carry_cell.set(usize::MAX);
        }
        let cc = m.carry_cell.get();
        if cc != usize::MAX && pos0 > 0 && cc + 1 == pos0 {
            self.mtp_cell_run(first_token, m.deferred_r, cc, false, MTP_PIN_SLOTS - 1)?;
        }
        m.carry_cell.set(usize::MAX);
        Ok(())
    }

    /// Prefill hook (after the chunk): fill K/V cells for all internal token
    /// pairs and defer the chunk's last residual for the next token.
    pub(super) fn mtp_prefill_after(&self, pos0: usize, chunk: &[i32], wsbs: &[Ws]) -> Result<(), String> {
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        let m_len = chunk.len();
        for b in 0..m_len.saturating_sub(1) {
            self.mtp_cell_run(chunk[b + 1], wsbs[b].r, pos0 + b, false, b)?;
        }
        let last_b = m_len - 1;
        self.be
            .copy_d2d_async(m.deferred_r, wsbs[last_b].r, m.hc_dim * 4)
            .map_err(|e| format!("copy deferred_r: {e}"))?;
        self.bar()?;
        m.carry_cell.set(pos0 + last_b);
        Ok(())
    }

    pub(super) fn mtp_snap_restore(&self, slot: usize) -> Result<(), String> {
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        let base = m.snap_buf + (slot * m.snap_slot_bytes) as u64;
        for &(dst, off, len) in m.snap_copies.iter() {
            self.be
                .copy_d2d_async(dst, base + off as u64, len)
                .map_err(|e| format!("restore snapshot: {e}"))?;
        }
        self.bar()?;
        Ok(())
    }

    pub(super) fn mtp_bump_tokens(&self, n: usize) {
        if !self.quiet.get() && self.cpu_expert {
            for _ in 0..n {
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
    }

    /// Final hyper-connection mixer read for several window slots at once.
    fn gr_read_out_mt(&self, wsbs: &[Ws]) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let m = wsbs.len();
        let stride = self.ws_off.total;
        let o = &self.ws_off;
        for ws in wsbs.iter() {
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
                        KernelArg::U32(0),
                    ],
                    [hc as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_gr_norm_w (out mt): {e}"))?;
        }
        self.bar()?;
        let xq0 = self.ws_field0(o.xq);
        let lo0 = self.ws_field0(o.lo);
        self.launch_gemv_mt(
            self.out_hc_down.ty,
            lo0,
            xq0,
            &self.out_hc_down,
            2,
            1.0f32 / hc as f32,
            m,
            stride,
            stride,
        )?;
        self.bar()?;
        let xn0 = self.ws_field0(o.xn);
        let mixed0 = self.ws_field0(o.mixed);
        self.be
            .launch_wg(
                "hm_gr_up_mix_mt",
                &[
                    KernelArg::Ptr(mixed0),
                    KernelArg::Ptr(lo0),
                    KernelArg::Ptr(self.out_hc_up.ptr),
                    KernelArg::Ptr(xn0),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(self.out_hc_up.k as u32),
                    KernelArg::U32(hc as u32),
                    KernelArg::U32(self.out_hc_up.ty),
                    KernelArg::U32(self.out_hc_up.row_bytes as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(stride as u32),
                    KernelArg::U32(stride as u32),
                ],
                [n.div_ceil(8) as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_gr_up_mix_mt (out mt): {e}"))?;
        self.bar()?;
        Ok(())
    }

    /// LM head over all window rows in one pass (Q6_K multi-token kernel).
    fn head_rows_mt(&self, wsbs: &[Ws], m: usize) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let mt = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        let vocab = cfg.vocab_size;
        let stride = self.ws_off.total;
        let x0 = self.ws_field0(self.ws_off.mixed);
        let h = &self.head;
        if h.ty == 14 && h.xmx_ptr != 0 && h.k == cfg.hidden_size && h.k % 32 == 0 {
            let grid_n = h.n.div_ceil(16).max(1) as u32;
            let grid_y = m.div_ceil(8).max(1) as u32;
            self.be
                .launch_wg(
                    "xmx_q8",
                    &[
                        KernelArg::Ptr(x0),
                        KernelArg::Ptr(h.xmx_ptr),
                        KernelArg::Ptr(mt.verify_logits),
                        KernelArg::I32(m as i32),
                        KernelArg::I32(h.n as i32),
                        KernelArg::I32(h.k as i32),
                        KernelArg::I32(stride as i32),
                        KernelArg::I32(vocab as i32),
                        KernelArg::I32(0),
                        KernelArg::F32(0.0),
                    ],
                    [grid_n * grid_y, 1, 1],
                    1,
                )
                .map_err(|e| format!("verify head xmx_q8: {e}"))?;
        } else if h.ty == 14 && h.k == cfg.hidden_size && h.row_bytes == (h.k >> 8) * 210 {
            let grid = (h.n.div_ceil(16)).max(1) as u32;
            self.be
                .launch_wg(
                    "hm_gemv_q6_k_mt",
                    &[
                        KernelArg::Ptr(mt.verify_logits),
                        KernelArg::Ptr(x0),
                        KernelArg::Ptr(h.ptr),
                        KernelArg::U32(h.n as u32),
                        KernelArg::U32(h.k as u32),
                        KernelArg::U32(0),
                        KernelArg::F32(0.0),
                        KernelArg::U32(m as u32),
                        KernelArg::U32(stride as u32),
                        KernelArg::U32(vocab as u32),
                    ],
                    [grid, 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_gemv_q6_k_mt: {e}"))?;
        } else {
            for b in 0..m {
                let y = mt.verify_logits + (b * vocab) as u64 * 4;
                self.enqueue_gemv(h, wsbs[b].mixed, y)?;
            }
        }
        self.bar()?;
        Ok(())
    }

    /// Verify-window forward through the main model (layer-major batched path,
    /// same numerics as prefill chunks) returning the greedy argmax per row.
    /// Device snapshots of the GDN/PLE state are taken according to
    /// `snap_active` (number of prefix slots). Session host fields are not
    /// modified; per-row residuals stay in the workspace slots.
    /// Row-wise greedy argmax of `rows` vocab rows into `ids`. The split path
    /// spreads each row over up to 32 work-groups: a single-WG scan is
    /// DRAM-latency bound (248320 serial loads: ~1.5 ms at 64 threads, 0.44 ms
    /// at 256), while split+merge lands in ~0.05 ms. `HAOMANA_ARGMAX_SPLIT=0`
    /// falls back to the one-WG kernel (256 threads).
    fn mtp_argmax_rows(
        &self,
        logits: u64,
        ids: u64,
        part: u64,
        vocab: usize,
        rows: usize,
    ) -> Result<(), String> {
        let split_on = std::env::var("HAOMANA_ARGMAX_SPLIT").ok().as_deref() != Some("0");
        if !split_on {
            return self
                .be
                .launch_wg(
                    "hm_argmax_rows",
                    &[
                        KernelArg::Ptr(logits),
                        KernelArg::Ptr(ids),
                        KernelArg::U32(vocab as u32),
                        KernelArg::U32(rows as u32),
                        KernelArg::U32(vocab as u32),
                    ],
                    [rows as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("hm_argmax_rows: {e}"));
        }
        let nsplits = (64 / rows.max(1)).clamp(4, 32);
        let pidx = part + (MTP_MAX_ROWS * 32 * 4) as u64;
        self.be
            .launch_wg(
                "hm_argmax_split",
                &[
                    KernelArg::Ptr(logits),
                    KernelArg::Ptr(part),
                    KernelArg::Ptr(pidx),
                    KernelArg::U32(vocab as u32),
                    KernelArg::U32(rows as u32),
                    KernelArg::U32(vocab as u32),
                    KernelArg::U32(nsplits as u32),
                ],
                [(rows * nsplits) as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_argmax_split: {e}"))?;
        self.bar()?;
        self.be
            .launch_wg(
                "hm_argmax_merge",
                &[
                    KernelArg::Ptr(part),
                    KernelArg::Ptr(pidx),
                    KernelArg::Ptr(ids),
                    KernelArg::U32(rows as u32),
                    KernelArg::U32(nsplits as u32),
                ],
                [rows as u32, 1, 1],
                64,
            )
            .map_err(|e| format!("hm_argmax_merge: {e}"))?;
        Ok(())
    }

    pub(super) fn verify_chunk(&self, s: &mut Session, chunk: &[i32]) -> Result<Vec<u32>, String> {
        let cfg = &self.model.cfg;
        let pos0 = s.pos;
        let m = chunk.len();
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let hc_dim = hc * n;
        if m == 0 || m > MTP_MAX_ROWS {
            return Err(format!("verify_chunk: window {m} outside 1..={MTP_MAX_ROWS}"));
        }
        if pos0 + m > self.qsa_max_ctx {
            return Err(format!(
                "verify_chunk: position {} exceeds device KV cache capacity {}",
                pos0 + m - 1,
                self.qsa_max_ctx
            ));
        }
        self.ensure_qsa_kv_capacity(pos0 + m)?;
        let stats_on = !self.quiet.get() && self.perf.enabled;
        let moe_prof_on = std::env::var_os("HAOMANA_MOE_PROF").is_some();
        if moe_prof_on {
            moe_prof_reset();
        }
        miss_prof_reset();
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
        let vprof = std::env::var_os("HAOMANA_VERIFY_PROF").is_some();
        let vts_on = std::env::var_os("HAOMANA_VERIFY_TS").is_some();
        if vts_on {
            PREFILL_TS.with(|c| c.set(0));
        }
        let tv0 = Instant::now();
        self.ple_prefetch_chunk(s, pos0, chunk);
        self.ensure_device_state(s)?;
        let wsbs: Vec<Ws> = (0..m).map(|b| self.ws_view(b)).collect();
        let emb_w = Weight::new(&self.model.g, "token_embd.weight")?;
        let mut emb = vec![0f32; n];
        let mut r_hosts: Vec<Vec<f32>> = Vec::with_capacity(m);
        for b in 0..m {
            let token = chunk[b];
            if token < 0 || token as usize >= emb_w.nrows {
                return Err(format!("token {token} outside vocab {}", emb_w.nrows));
            }
            emb_w.dequant_row(token as usize, &mut emb)?;
            round_bf16_inplace(&mut emb);
            let mut r_host = vec![0f32; hc_dim];
            for c in 0..hc {
                r_host[c * n..(c + 1) * n].copy_from_slice(&emb);
            }
            r_hosts.push(r_host);
            self.be
                .copy_h2d_async(wsbs[b].r, r_hosts[b].as_ptr() as *const u8, hc_dim * 4)
                .map_err(|e| format!("upload r (verify slot {b}): {e}"))?;
        }
        self.bar()?;
        // Speculative verify: only slot 0 is the real pending token; draft rows
        // are frequently rejected, so admitting their misses costs blocking
        // staging DMA and thrashes the LFU cache with cold experts.  Keep the
        // admission budget on the anchor row only (scaled by the window so the
        // anchor's misses are not throttled), unless explicitly restoring the
        // legacy all-rows policy for A/B (`HAOMANA_VERIFY_ADMIT_ALL=1`).
        let admit_all = std::env::var_os("HAOMANA_VERIFY_ADMIT_ALL").is_some();
        let anchor_budget = if admit_all { self.admit_max } else { self.admit_max * m };
        let admits: Vec<Cell<usize>> = (0..m)
            .map(|b| Cell::new(if b == 0 || admit_all { anchor_budget } else { 0 }))
            .collect();
        // Record per-layer draft-row routes when the merged MoE path runs so
        // accepted draft rows can join the LFU cache after acceptance.
        let capture_routes = self.cpu_expert
            && !self.quiet.get()
            && std::env::var_os("HAOMANA_MOE_LEGACY").is_none();
        if capture_routes {
            let vtopk = cfg.n_expert_used;
            let mut routes = self.verify_routes.borrow_mut();
            routes.clear();
            routes.resize(cfg.n_layer * m * vtopk, 0);
            drop(routes);
            self.verify_m.set(m);
            self.verify_topk.set(vtopk);
        } else {
            self.verify_m.set(0);
        }
        self.verify_capture.set(capture_routes);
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
        let snap_slots = self.mtp.as_ref().map(|mt| mt.snap_active.get()).unwrap_or(0);
        let mut pending_write = false;
        let (mut v_att, mut v_pre, mut v_moe) = (0f64, 0f64, 0f64);
        let (mut v_gr1, mut v_attn, mut v_gr2, mut v_router, mut v_pump) =
            (0f64, 0f64, 0f64, 0f64, 0f64);
        let t_layers = Instant::now();
        for layer in 0..cfg.n_layer {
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
                for b in 0..m {
                    let p = pos0 + b;
                    let t0 = chunk[b];
                    let p1 = chunk_token_at(s, chunk, pos0, p as isize - 1);
                    let p2 = chunk_token_at(s, chunk, pos0, p as isize - 2);
                    let head = (s.ple_head + b) % state_len;
                    self.ple_update_ws(&wsbs[b], t0, p1, p2, head, b, true)?;
                    if snap_slots > 0 && b < snap_slots {
                        if let Some(mt) = &self.mtp {
                            let dst = mt.snap_buf
                                + (b * mt.snap_slot_bytes) as u64
                                + mt.snap_ple_off as u64;
                            self.be
                                .copy_d2d_async(dst, self.ws.ple_ring, mt.snap_ple_bytes)
                                .map_err(|e| format!("snapshot ple ring: {e}"))?;
                            self.bar()?;
                        }
                    }
                }
            }
            let t_l = Instant::now();
            self.gr_read_mt(layer, false, pending_write, &wsbs)?;
            pending_write = false;
            let t_la = Instant::now();
            v_gr1 += t_la.duration_since(t_l).as_secs_f64() * 1e3;
            if cfg.recurrent_layers[layer] {
                self.gdn_layer_mt(layer, &wsbs)?;
            } else {
                self.qsa_layer_mt(layer, pos0, &wsbs)?;
            }
            v_attn += t_la.elapsed().as_secs_f64() * 1e3;
            v_att += t_l.elapsed().as_secs_f64() * 1e3;
            let t_m = Instant::now();
            pending_write = true;
            self.gr_read_mt(layer, true, pending_write, &wsbs)?;
            let t_lb = Instant::now();
            v_gr2 += t_lb.duration_since(t_m).as_secs_f64() * 1e3;
            let moe_legacy = std::env::var_os("HAOMANA_MOE_LEGACY").is_some();
            let router_overlap = !moe_legacy
                && std::env::var_os("HAOMANA_ROUTER_OVERLAP").map_or(true, |v| v != "0");
            if router_overlap {
                self.moe_pre_router_mt(layer, m)?;
                self.bar()?;
            } else {
                self.moe_pre_mt(layer, m)?;
            }
            let t_lc = Instant::now();
            v_router += t_lc.duration_since(t_lb).as_secs_f64() * 1e3;
            // Hide the pinned staging copy of admitted experts in this
            // layer's dense + router GPU window, as the prefill path does.
            self.stage_pump_copy(PUMP_MAX)?;
            v_pump += t_lc.elapsed().as_secs_f64() * 1e3;
            v_pre += t_m.elapsed().as_secs_f64() * 1e3;
            let t_mo = Instant::now();
            if moe_legacy {
                for b in 0..m {
                    self.batch_route_slot.set(b);
                    self.moe_layer_dev_post(layer, &wsbs[b], &admits[b], false)?;
                }
            } else {
                self.moe_layer_mt(layer, &wsbs, &admits, false, router_overlap)?;
            }
            v_moe += t_mo.elapsed().as_secs_f64() * 1e3;
            pending_write = true;
            if std::env::var_os("HAOMANA_VERIFY_TRACE").is_some() {
                for ws in wsbs.iter() {
                    self.gr_write_dev(ws)?;
                }
                pending_write = false;
                self.bar()?;
                for b in 0..m {
                    self.be
                        .copy_d2h_async(self.pinned_r as *mut u8, wsbs[b].r, hc_dim * 4)
                        .map_err(|e| format!("vtrace r: {e}"))?;
                    self.be.sync_inner().map_err(|e| e.to_string())?;
                    let rr = unsafe { std::slice::from_raw_parts(self.pinned_r as *const f32, hc_dim) };
                    let norm: f64 = rr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                    eprintln!(
                        "[vtrace] row={b} pos={} L{layer} r0={:.6} r1={:.6} |r|={:.4}",
                        pos0 + b, rr[0], rr[1], norm
                    );
                }
            }
        }
        self.verify_capture.set(false);
        let d_layers = t_layers.elapsed().as_secs_f64() * 1e3;
        let t_tail = Instant::now();
        for b in 0..m {
            self.gr_write_dev(&wsbs[b])?;
        }
        self.gr_read_out_mt(&wsbs)?;
        let d_wr = t_tail.elapsed().as_secs_f64() * 1e3;
        let t_head = Instant::now();
        self.head_rows_mt(&wsbs, m)?;
        let mt = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        self.mtp_argmax_rows(mt.verify_logits, mt.arg_ids, mt.arg_part, cfg.vocab_size, m)?;
        self.bar()?;
        self.be
            .copy_d2h_async(mt.pinned_ids as *mut u8, mt.arg_ids, m * 4)
            .map_err(|e| format!("copy argmax ids: {e}"))?;
        let d_hl = t_head.elapsed().as_secs_f64() * 1e3;
        let t_sync = Instant::now();
        self.flush_staging()?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        self.stage_wait()?;
        if std::env::var_os("HAOMANA_VERIFY_TOPLOG").is_some() {
            let vocab = cfg.vocab_size;
            let nbytes = m * vocab * 4;
            if let Ok(host) = self.be.alloc_host_pinned(nbytes) {
                if self.be.copy_d2h_async(host as *mut u8, mt.verify_logits, nbytes).is_ok() {
                    let _ = self.be.sync_inner();
                    let all = unsafe { std::slice::from_raw_parts(host as *const f32, m * vocab) };
                    for r in 0..m {
                        let row = &all[r * vocab..(r + 1) * vocab];
                        let mut top: Vec<(f32, u32)> = Vec::new();
                        for (i, &v) in row.iter().enumerate() {
                            if top.len() < 5 {
                                top.push((v, i as u32));
                                top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                            } else if v > top[4].0 {
                                top[4] = (v, i as u32);
                                top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                            }
                        }
                        eprintln!("[verify-toplog] row={r} pos={} top={:?}", pos0 + r, top);
                    }
                    let _ = self.be.free(host);
                }
            }
        }
        if vprof {
            let lc = self.be.launch_counters().0.saturating_sub(launch0);
            eprintln!(
                "[verify-prof] m={m} launches={lc} prelude={:.2} layers={:.2} wr={:.2} head+argmax={:.2} sync={:.2} total={:.2} | att={v_att:.2} pre={v_pre:.2} moe={v_moe:.2} | gr1={v_gr1:.2} attn={v_attn:.2} gr2={v_gr2:.2} router={v_router:.2} pump={v_pump:.2}",
                t_layers.duration_since(tv0).as_secs_f64() * 1e3,
                d_layers,
                d_wr,
                d_hl,
                t_sync.elapsed().as_secs_f64() * 1e3,
                tv0.elapsed().as_secs_f64() * 1e3
            );
        }
        self.batch_mode.set(false);
        if let Some(d) = &self.dflash {
            d.finish_taps(m)?;
        }
        let ids: Vec<u32> = unsafe { std::slice::from_raw_parts(mt.pinned_ids as *const u32, m) }.to_vec();
        if trace_on {
            let routes = self.batch_routes.borrow();
            if let Some(f) = self.route_trace.borrow_mut().as_mut() {
                for r in routes.iter() {
                    let _ = f.write_all(r);
                }
            }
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
        if moe_prof_on {
            moe_prof_print();
        }
        miss_prof_print(pos0, m);
        if vts_on {
            PREFILL_TS.with(|c| c.set(usize::MAX));
            let n = cfg.n_layer * PTS_PER_LAYER;
            let ts = unsafe { std::slice::from_raw_parts(self.pinned_seq as *const u64, n) };
            let sub = |l: usize, a: usize, bb: usize| {
                (ts[l * PTS_PER_LAYER + bb].wrapping_sub(ts[l * PTS_PER_LAYER + a])) as f64 * 0.0515 / 1000.0
            };
            let (mut s_gn, mut s_proj, mut s_att, mut s_rest, mut s_up, mut s_job, mut s_gu, mut s_act, mut s_dn, mut s_comb) =
                (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            for l in 0..cfg.n_layer {
                s_gn += sub(l, 16, 17);
                s_proj += sub(l, 17, 13);
                if cfg.recurrent_layers[l] {
                    s_att += sub(l, 13, 14);
                    s_rest += sub(l, 14, 6);
                } else {
                    s_att += sub(l, 13, 15);
                    s_rest += sub(l, 15, 6);
                }
                s_up += sub(l, 6, 7);
                s_job += sub(l, 7, 8);
                s_gu += sub(l, 8, 9);
                s_act += sub(l, 9, 10);
                s_dn += sub(l, 10, 11);
                s_comb += sub(l, 11, 12);
            }
            eprintln!(
                "[verify-ts] m={m} grnorm={:.2} proj={:.2} att={:.2} rest={:.2} upload={:.2} job={:.2} gu={:.2} act+dwait={:.2} down={:.2} comb={:.2} ms",
                s_gn, s_proj, s_att, s_rest, s_up, s_job, s_gu, s_act, s_dn, s_comb
            );
            for l in 0..cfg.n_layer.min(4) {
                eprintln!(
                    "[verify-ts-l] L{l} gn={:.2} proj={:.2} att={:.2} rest={:.2} up={:.2} job={:.2} gu={:.2} act={:.2} dn={:.2}",
                    sub(l, 16, 17), sub(l, 17, 13),
                    if cfg.recurrent_layers[l] { sub(l, 13, 14) } else { sub(l, 13, 15) },
                    if cfg.recurrent_layers[l] { sub(l, 14, 6) } else { sub(l, 15, 6) },
                    sub(l, 6, 7), sub(l, 7, 8), sub(l, 8, 9), sub(l, 9, 10), sub(l, 10, 11)
                );
            }
        }
        Ok(ids)
    }

    /// One MTP cell forward. `r_in` is the paired residual (main R_i for the
    /// first cell of a chain, the draft layer's own residual for later cells).
    /// `full=false` runs the K/V-only front used to catch up accepted cells.
    pub(super) fn mtp_cell_run(
        &self,
        token: i32,
        r_in: u64,
        cell: usize,
        full: bool,
        pin_slot: usize,
    ) -> Result<Option<i32>, String> {
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        let n = m.n;
        let hc = m.hc;
        let hc_dim = m.hc_dim;
        let topk = m.topk;
        let ff = m.ff;
        let nh = m.nh;
        let nkv = m.nkv;
        let hd = m.hd;
        let n_rot = m.n_rot;
        if cell >= m.max_ctx {
            return Err(format!("MTP cell {cell} exceeds cache {}", m.max_ctx));
        }
        self.ensure_mtp_kv(cell + 1)?;
        let first_cell = m.first_cell.get();
        if cell < first_cell {
            return Err(format!("MTP cell {cell} before first valid cell {first_cell}"));
        }
        // Embedding from the main model's token table (same bf16 rounding as decode).
        let emb_w = Weight::new(&self.model.g, "token_embd.weight")?;
        if token < 0 || token as usize >= emb_w.nrows {
            return Err(format!("MTP token {token} outside vocab {}", emb_w.nrows));
        }
        if pin_slot >= m.emb_slots {
            return Err(format!("mtp pin slot {pin_slot} >= {}", m.emb_slots));
        }
        let t_cell0 = Instant::now();
        let mut t_prev = t_cell0;
        let timing = std::env::var_os("HAOMANA_MTP_TIMING").is_some();
        let mut mark = |name: &str, t_prev: &mut Instant| {
            if timing {
                let _ = self.be.sync_inner();
                let now = Instant::now();
                eprintln!("[mtp-cell] cell={cell} full={full} {name}={:.2}ms", now.duration_since(*t_prev).as_secs_f64() * 1e3);
                *t_prev = now;
            }
        };
        let psrc = m.pinned_emb + (pin_slot as u64) * (n as u64 * 4);
        {
            let buf = unsafe { std::slice::from_raw_parts_mut(psrc as *mut f32, n) };
            emb_w.dequant_row(token as usize, buf)?;
            round_bf16_inplace(buf);
        }
        self.be
            .copy_h2d_async(m.emb, psrc as *const u8, n * 4)
            .map_err(|e| format!("upload mtp emb: {e}"))?;
        self.bar()?;
        self.be
            .launch(
                "hm_gr_norm",
                &[
                    KernelArg::Ptr(m.hn),
                    KernelArg::Ptr(m.hnq),
                    KernelArg::Ptr(r_in),
                    KernelArg::Ptr(m.pre_norm_hid),
                    KernelArg::U32(hc_dim as u32),
                    KernelArg::U32(1),
                    KernelArg::F32(m.eps),
                ],
                [1, 1, 1],
            )
            .map_err(|e| format!("mtp hm_gr_norm (hidden): {e}"))?;
        self.be
            .launch(
                "hm_gr_norm",
                &[
                    KernelArg::Ptr(m.en),
                    KernelArg::Ptr(m.enq),
                    KernelArg::Ptr(m.emb),
                    KernelArg::Ptr(m.pre_norm_emb),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(1),
                    KernelArg::F32(m.eps),
                ],
                [1, 1, 1],
            )
            .map_err(|e| format!("mtp hm_gr_norm (emb): {e}"))?;
        self.bar()?;
        // fc_embedding(en) + fc_hidden per stream (multi-token GEMV, M=4 streams).
        // Use the bf16-rounded norm outputs and bf16-round the projections, as in
        // the trained bf16 MTP layer (AILA does the same via bf16 buffers).
        self.enqueue_gemv_flags(&m.fc_embedding, m.enq, m.e2, 1)?;
        self.launch_gemv_mt(m.fc_hidden.ty, m.h2, m.hnq, &m.fc_hidden, 1, 0.0, hc, n, n)?;
        self.bar()?;
        self.be
            .launch(
                "hm_add_streams",
                &[
                    KernelArg::Ptr(m.ws.r),
                    KernelArg::Ptr(m.h2),
                    KernelArg::Ptr(m.e2),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(hc as u32),
                ],
                [wg(n), 1, 1],
            )
            .map_err(|e| format!("mtp hm_add_streams: {e}"))?;
        self.bar()?;
        // Attention hyper-connection read.
        self.gr_read_core(&m.ws, m.attn_hc_norm, &m.batch_attn_hc, &m.attn_hc_up, false)?;
        let mixed = m.ws.mixed;
        let slot_f = nkv * hd;
        let rk4_kv = m.kv_quant == 3;
        let (kslot, vslot) = if rk4_kv {
            (m.kf, m.vf)
        } else {
            (
                m.k_cache.get() + (cell * slot_f) as u64 * 4,
                m.v_cache.get() + (cell * slot_f) as u64 * 4,
            )
        };
        self.enqueue_gemv(&m.k_proj, mixed, kslot)?;
        self.enqueue_gemv(&m.v_proj, mixed, vslot)?;
        if full {
            self.enqueue_gemv(&m.q_proj, mixed, m.ws.qsa_qfull)?;
        }
        self.bar()?;
        let nh_arg = if full { nh as u32 } else { 0u32 };
        let grid_n = (nkv + if full { nh } else { 0 }) as u32;
        self.be
            .launch(
                "hm_qsa_norm_rope_m",
                &[
                    KernelArg::Ptr(self.rope_tab),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(m.k_norm),
                    KernelArg::Ptr(m.ws.qsa_qn),
                    KernelArg::Ptr(m.ws.qsa_qfull),
                    KernelArg::Ptr(m.q_norm),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(m.k_norm),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(m.k_norm),
                    KernelArg::Ptr(self.rope_inv),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(nh_arg),
                    KernelArg::U32(0),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(0),
                    KernelArg::U32(n_rot as u32),
                    KernelArg::U32(cell as u32),
                    KernelArg::F32(m.eps),
                    KernelArg::U32(0),
                    KernelArg::Ptr(kslot),
                    KernelArg::Ptr(kslot),
                    KernelArg::U32(0),
                    KernelArg::U32(0),
                    KernelArg::U32(1),
                    KernelArg::U32(0),
                ],
                [grid_n, 1, 1],
            )
            .map_err(|e| format!("mtp hm_qsa_norm_rope_m: {e}"))?;
        self.bar()?;
        if rk4_kv {
            self.be
                .launch_wg(
                    "hm_qsa_kv_quant_rk4",
                    &[
                        KernelArg::Ptr(m.kf),
                        KernelArg::Ptr(m.vf),
                        KernelArg::Ptr(m.k_q.get()),
                        KernelArg::Ptr(m.k_s.get()),
                        KernelArg::Ptr(m.v_q.get()),
                        KernelArg::Ptr(m.v_s.get()),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(cell as u32),
                    ],
                    [nkv as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("mtp hm_qsa_kv_quant_rk4: {e}"))?;
            if full {
                self.be
                    .launch_wg(
                        "hm_qsa_q_rot_rk4",
                        &[
                            KernelArg::Ptr(m.ws.qsa_qn),
                            KernelArg::Ptr(m.ws.qsa_qn),
                            KernelArg::U32(nh as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(hd as u32),
                        ],
                        [nh as u32, 1, 1],
                        256,
                    )
                    .map_err(|e| format!("mtp hm_qsa_q_rot_rk4: {e}"))?;
            }
            self.bar()?;
        }
        mark("emb+norm+proj", &mut t_prev);
        if !full {
            return Ok(None);
        }
        // Dense causal attention over cells [first_cell .. cell].
        let n_valid = cell - first_cell + 1;
        let kbase = m.k_cache.get() + (first_cell * slot_f) as u64 * 4;
        let vbase = m.v_cache.get() + (first_cell * slot_f) as u64 * 4;
        let rk4_kq = m.k_q.get() + (first_cell * nkv * (hd / 2)) as u64;
        let rk4_ks = m.k_s.get() + (first_cell * nkv * 4 * 2) as u64;
        let rk4_vq = m.v_q.get() + (first_cell * nkv * (hd / 2)) as u64;
        let rk4_vs = m.v_s.get() + (first_cell * nkv * 8 * 2) as u64;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        // Dense causal attention over the draft K/V cells: split-cell
        // (flash-decoding style) over contiguous ids so the long draft cache
        // is read by many work-groups in parallel instead of one per head.
        let split_dec = std::env::var_os("HAOMANA_QSA_ATTN_OLD").is_none()
            && !matches!(
                std::env::var("HAOMANA_QSA_DEC_SPLIT").as_deref(),
                Ok("0") | Ok("false")
            );
        if split_dec && n_valid > 256 {
            let ns_min = n_valid.div_ceil(288).max(1);
            // QSA_DEC_MAXSPLIT bounds the partials buffer; for very long
            // draft caches (n_valid > 288*maxsplit) fall back to the
            // non-split path instead of clamping below ns_min (which panics).
            if ns_min <= QSA_DEC_MAXSPLIT {
                let nsplits = n_valid.div_ceil(256).clamp(ns_min, QSA_DEC_MAXSPLIT);
            let pstride = hd + 4;
            if rk4_kv {
                self.be
                    .launch_wg(
                        "hm_qsa_attn_dec_rk4",
                        &[
                            KernelArg::Ptr(self.qsa_dec_part),
                            KernelArg::Ptr(m.ws.qsa_logits),
                            KernelArg::Ptr(m.ws.qsa_qn),
                            KernelArg::Ptr(rk4_kq),
                            KernelArg::Ptr(rk4_ks),
                            KernelArg::Ptr(rk4_vq),
                            KernelArg::Ptr(rk4_vs),
                            KernelArg::U32((n_valid - 1) as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(n_valid as u32),
                            KernelArg::U32(nsplits as u32),
                            KernelArg::F32(scale),
                            KernelArg::U32(pstride as u32),
                            KernelArg::U32(0),
                        ],
                        [nh as u32, nsplits as u32, 1],
                        256,
                    )
                    .map_err(|e| format!("mtp hm_qsa_attn_dec_rk4: {e}"))?;
            } else {
            self.be
                .launch_wg(
                    "hm_qsa_attn_dec",
                    &[
                        KernelArg::Ptr(self.qsa_dec_part),
                        KernelArg::Ptr(m.ws.qsa_logits),
                        KernelArg::Ptr(m.ws.qsa_qn),
                        KernelArg::Ptr(kbase),
                        KernelArg::Ptr(vbase),
                        KernelArg::U32((n_valid - 1) as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(n_valid as u32),
                        KernelArg::U32(nsplits as u32),
                        KernelArg::F32(scale),
                        KernelArg::U32(pstride as u32),
                        KernelArg::U32(0),
                    ],
                    [nh as u32, nsplits as u32, 1],
                    256,
                )
                .map_err(|e| format!("mtp hm_qsa_attn_dec: {e}"))?;
            }
            self.bar()?;
            self.be
                .launch_wg(
                    "hm_qsa_attn_dec_merge",
                    &[
                        KernelArg::Ptr(m.ws.qsa_attn),
                        KernelArg::Ptr(self.qsa_dec_part),
                        KernelArg::Ptr(m.ws.qsa_qfull),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(nsplits as u32),
                        KernelArg::U32(pstride as u32),
                    ],
                    [nh as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("mtp hm_qsa_attn_dec_merge: {e}"))?;
            } else if rk4_kv {
                self.be
                    .launch_wg(
                        "hm_qsa_attn_v2_rk4",
                        &[
                            KernelArg::Ptr(m.ws.qsa_attn),
                            KernelArg::Ptr(m.ws.qsa_logits),
                            KernelArg::Ptr(m.ws.qsa_qn),
                            KernelArg::Ptr(m.ws.qsa_qfull),
                            KernelArg::Ptr(rk4_kq),
                            KernelArg::Ptr(rk4_ks),
                            KernelArg::Ptr(rk4_vq),
                            KernelArg::Ptr(rk4_vs),
                            KernelArg::Ptr(m.ws.qsa_logits),
                            KernelArg::U32(0),
                            KernelArg::U32(n_valid as u32),
                            KernelArg::U32(n_valid as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(m.max_ctx as u32),
                            KernelArg::F32(scale),
                        ],
                        [nh as u32, 1, 1],
                        256,
                    )
                    .map_err(|e| format!("mtp hm_qsa_attn_v2_rk4: {e}"))?;
            } else {
                // too many cells for the split buffer: use the single-WG path
                self.be
                    .launch_wg(
                        "hm_qsa_attn_v2",
                        &[
                            KernelArg::Ptr(m.ws.qsa_attn),
                            KernelArg::Ptr(m.ws.qsa_logits),
                            KernelArg::Ptr(m.ws.qsa_qn),
                            KernelArg::Ptr(m.ws.qsa_qfull),
                            KernelArg::Ptr(kbase),
                            KernelArg::Ptr(vbase),
                            KernelArg::Ptr(m.ws.qsa_logits),
                            KernelArg::U32(0),
                            KernelArg::U32(n_valid as u32),
                            KernelArg::U32(n_valid as u32),
                            KernelArg::U32(nkv as u32),
                            KernelArg::U32(hd as u32),
                            KernelArg::U32(group as u32),
                            KernelArg::U32(m.max_ctx as u32),
                            KernelArg::F32(scale),
                        ],
                        [nh as u32, 1, 1],
                        256,
                    )
                    .map_err(|e| format!("mtp hm_qsa_attn_v2: {e}"))?;
            }
        } else if rk4_kv {
            self.be
                .launch_wg(
                    "hm_qsa_attn_v2_rk4",
                    &[
                        KernelArg::Ptr(m.ws.qsa_attn),
                        KernelArg::Ptr(m.ws.qsa_logits),
                        KernelArg::Ptr(m.ws.qsa_qn),
                        KernelArg::Ptr(m.ws.qsa_qfull),
                        KernelArg::Ptr(rk4_kq),
                        KernelArg::Ptr(rk4_ks),
                        KernelArg::Ptr(rk4_vq),
                        KernelArg::Ptr(rk4_vs),
                        KernelArg::Ptr(m.ws.qsa_logits),
                        KernelArg::U32(0),
                        KernelArg::U32(n_valid as u32),
                        KernelArg::U32(n_valid as u32),
                        KernelArg::U32(nkv as u32),
                        KernelArg::U32(hd as u32),
                        KernelArg::U32(group as u32),
                        KernelArg::U32(m.max_ctx as u32),
                        KernelArg::F32(scale),
                    ],
                    [nh as u32, 1, 1],
                    256,
                )
                .map_err(|e| format!("mtp hm_qsa_attn_v2_rk4: {e}"))?;
        } else {
            let attn_args = [
                KernelArg::Ptr(m.ws.qsa_attn),
                KernelArg::Ptr(m.ws.qsa_logits),
                KernelArg::Ptr(m.ws.qsa_qn),
                KernelArg::Ptr(m.ws.qsa_qfull),
                KernelArg::Ptr(kbase),
                KernelArg::Ptr(vbase),
                KernelArg::Ptr(m.ws.qsa_logits),
                KernelArg::U32(0),
                KernelArg::U32(n_valid as u32),
                KernelArg::U32(n_valid as u32),
                KernelArg::U32(nkv as u32),
                KernelArg::U32(hd as u32),
                KernelArg::U32(group as u32),
                KernelArg::U32(m.max_ctx as u32),
                KernelArg::F32(scale),
            ];
            if std::env::var_os("HAOMANA_QSA_ATTN_OLD").is_some() {
                self.be
                    .launch("hm_qsa_attn", &attn_args, [nh as u32, 1, 1])
                    .map_err(|e| format!("mtp hm_qsa_attn: {e}"))?;
            } else {
                self.be
                    .launch_wg("hm_qsa_attn_v2", &attn_args, [nh as u32, 1, 1], 256)
                    .map_err(|e| format!("mtp hm_qsa_attn_v2: {e}"))?;
            }
        }
        self.bar()?;
        mark("attn", &mut t_prev);
        self.enqueue_gemv_flags(&m.o_proj, m.ws.qsa_attn, m.ws.block_out, 1)?;
        self.bar()?;
        // MLP hyper-connection read with the attention write folded in.
        self.gr_read_core(&m.ws, m.mlp_hc_norm, &m.batch_mlp_hc, &m.mlp_hc_up, true)?;
        mark("o+hc", &mut t_prev);
        let mixed2 = m.ws.mixed;
        // Router + shared expert gate/up.
        self.enqueue_gemv(&m.router, mixed2, m.ws.router)?;
        let gu_sg = m.ws.gu + ((2 * topk) * ff) as u64 * 4;
        let gu_su = m.ws.gu + ((2 * topk + 1) * ff) as u64 * 4;
        self.enqueue_gemv(&m.shared_gate, mixed2, gu_sg)?;
        self.enqueue_gemv(&m.shared_up, mixed2, gu_su)?;
        self.bar()?;
        self.be
            .copy_d2h_async(m.pinned_router as *mut u8, m.ws.router, m.n_expert * 4)
            .map_err(|e| format!("mtp copy router: {e}"))?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        let rlogits = unsafe { std::slice::from_raw_parts_mut(m.pinned_router as *mut f32, m.n_expert) };
        cpu::softmax_inplace(rlogits);
        let mut order: Vec<usize> = (0..m.n_expert).collect();
        let cmp = |a: &usize, b: &usize| {
            rlogits[*b]
                .partial_cmp(&rlogits[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        };
        if topk < m.n_expert {
            order.select_nth_unstable_by(topk - 1, cmp);
        }
        order[..topk].sort_unstable_by(cmp);
        let sel = &order[..topk];
        let wsum: f32 = sel.iter().map(|&e| rlogits[e]).sum();
        let weights: Vec<f32> = sel.iter().map(|&e| rlogits[e] / wsum).collect();
        let bases: Vec<u64> = sel.iter().map(|&e| m.experts + (e as u64) * (m.blob_bytes as u64)).collect();
        unsafe {
            let pb = m.pinned_bases as *mut u64;
            let pw = m.pinned_weights as *mut f32;
            for i in 0..topk {
                *pb.add(i) = bases[i];
                *pw.add(i) = weights[i];
            }
        }
        self.be
            .copy_h2d_async(m.ws.bases, m.pinned_bases as *const u8, topk * 8)
            .map_err(|e| format!("mtp copy bases: {e}"))?;
        self.be
            .copy_h2d_async(m.ws.weights, m.pinned_weights as *const u8, topk * 4)
            .map_err(|e| format!("mtp copy weights: {e}"))?;
        self.bar()?;
        mark("router+route", &mut t_prev);
        let total_gu = topk * 2 * ff;
        self.be
            .launch_wg(
                "hm_mtp_moe_q8_gu",
                &[
                    KernelArg::Ptr(m.ws.gu),
                    KernelArg::Ptr(mixed2),
                    KernelArg::Ptr(m.ws.bases),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(ff as u32),
                    KernelArg::U32(topk as u32),
                    KernelArg::U32((ff * m.gu_row_bytes) as u32),
                    KernelArg::U32(m.gu_row_bytes as u32),
                ],
                [(total_gu / 8) as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_mtp_moe_q8_gu: {e}"))?;
        self.bar()?;
        mark("moe.gu", &mut t_prev);
        self.be
            .launch(
                "hm_moe_act_all",
                &[
                    KernelArg::Ptr(m.ws.acts),
                    KernelArg::Ptr(m.ws.gu),
                    KernelArg::Ptr(mixed2),
                    KernelArg::Ptr(m.gil),
                    KernelArg::Ptr(m.ws.g_gate),
                    KernelArg::U32(ff as u32),
                    KernelArg::U32(topk as u32),
                    KernelArg::U32(n as u32),
                    KernelArg::U32((2 * topk * ff) as u32),
                    KernelArg::U32((topk * ff) as u32),
                ],
                [(topk + 2) as u32, 1, 1],
            )
            .map_err(|e| format!("mtp hm_moe_act_all: {e}"))?;
        self.bar()?;
        mark("moe.act", &mut t_prev);
        let total_dn = (topk + 1) * n;
        self.be
            .launch_wg(
                "hm_mtp_moe_q8_down",
                &[
                    KernelArg::Ptr(m.ws.downs),
                    KernelArg::Ptr(m.ws.acts),
                    KernelArg::Ptr(m.ws.bases),
                    KernelArg::U32((2 * ff * m.gu_row_bytes) as u32),
                    KernelArg::Ptr(m.shared_down.ptr),
                    KernelArg::U32(m.shared_down.row_bytes as u32),
                    KernelArg::U32(ff as u32),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(topk as u32),
                    KernelArg::U32(m.d_row_bytes as u32),
                ],
                [(total_dn / 8) as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("hm_mtp_moe_q8_down: {e}"))?;
        self.bar()?;
        mark("moe.down", &mut t_prev);
        self.be
            .launch(
                "hm_moe_combine_v2",
                &[
                    KernelArg::Ptr(m.ws.block_out),
                    KernelArg::Ptr(m.ws.downs),
                    KernelArg::Ptr(m.ws.weights),
                    KernelArg::Ptr(m.ws.g_gate),
                    KernelArg::Ptr(m.ws.mixed),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(topk as u32),
                    KernelArg::U32(0),
                ],
                [wg(n), 1, 1],
            )
            .map_err(|e| format!("mtp hm_moe_combine_v2: {e}"))?;
        self.bar()?;
        self.gr_write_dev(&m.ws)?;
        // Final hyper-connection mixer -> draft head -> greedy token.
        self.gr_read_core(&m.ws, m.mixer_hc_norm, &m.batch_mixer, &m.mixer_hc_up, false)?;
        mark("combine+hc", &mut t_prev);
        self.enqueue_head(m.ws.mixed, m.verify_logits)?;
        self.bar()?;
        if timing {
            let _ = self.be.sync_inner();
            mark("head", &mut t_prev);
        }
        self.mtp_argmax_rows(m.verify_logits, m.arg_ids, m.arg_part, m.vocab, 1)?;
        self.bar()?;
        if timing {
            let _ = self.be.sync_inner();
            mark("argmax", &mut t_prev);
        }
        self.be
            .copy_d2h_async(m.pinned_ids as *mut u8, m.arg_ids, 4)
            .map_err(|e| format!("mtp copy argmax: {e}"))?;
        self.be.sync_inner().map_err(|e| e.to_string())?;
        mark("moe+head", &mut t_prev);
        let tok = unsafe { *(m.pinned_ids as *const u32) } as i32;
        Ok(Some(tok))
    }

    fn mtp_draft_chain(&self, next_token: i32, start_cell: usize, dmax: usize) -> Result<Vec<i32>, String> {
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        let mut drafts = Vec::with_capacity(dmax);
        let mut tok = next_token;
        for j in 0..dmax {
            let r_in = if j == 0 { m.spec_r } else { m.ws.r };
            let t = self
                .mtp_cell_run(tok, r_in, start_cell + j, true, MTP_PIN_SLOTS - 1)?
                .ok_or_else(|| "mtp full cell returned no token".to_string())?;
            drafts.push(t);
            tok = t;
        }
        Ok(drafts)
    }

    /// One speculative decode round: draft up to `max_drafts` tokens from the
    /// pending token, verify them with the main model and commit the accepted
    /// prefix (rolling the recurrent state back on rejection).
    pub fn spec_step(&self, s: &mut Session, pending_token: i32) -> Result<SpecStepOut, String> {
        let _op = self.op_begin();
        let m = self.mtp.as_ref().ok_or_else(|| "MTP draft layer not loaded".to_string())?;
        if !m.started.get() || s.pos != m.cursor.get() + 1 {
            self.spec_begin(s)?;
        }
        let cfg = &self.model.cfg;
        let old_pos = s.pos;
        let start_cell = m.cursor.get();
        if old_pos >= m.max_ctx {
            return Err(format!("spec_step: position {old_pos} exceeds MTP cache {}", m.max_ctx));
        }
        let timing = std::env::var_os("HAOMANA_MTP_TIMING").is_some();
        let t_draft = Instant::now();
        let dmax = m.max_drafts.min(m.max_ctx - 1 - old_pos);
        let drafts = if dmax > 0 {
            self.mtp_draft_chain(pending_token, start_cell, dmax)?
        } else {
            Vec::new()
        };
        let d_draft = t_draft.elapsed().as_secs_f64() * 1e3;
        let mut x: Vec<i32> = Vec::with_capacity(drafts.len() + 1);
        x.push(pending_token);
        x.extend_from_slice(&drafts);
        let mm = drafts.len();
        m.snap_active.set(mm);
        // Land the previous round's accepted-row staging DMA during the draft
        // step instead of blocking the end of the previous round.
        self.stage_wait()?;
        let t_verify = Instant::now();
        let ids_res = self.verify_chunk(s, &x);
        m.snap_active.set(0);
        let d_verify = t_verify.elapsed().as_secs_f64() * 1e3;
        let ids = ids_res?;
        let mut a = 0usize;
        while a < mm && ids[a] as i32 == drafts[a] {
            a += 1;
        }
        let next_token = ids[a] as i32;
        // Accepted draft rows are real tokens: commit their routed experts to
        // the LFU cache (rejected rows stay out).
        self.commit_verify_routes(a)?;
        if std::env::var_os("HAOMANA_MTP_DEBUG").is_some() {
            eprintln!(
                "[mtp] pos={old_pos} accepted={a}/{mm} drafts={:?} ids={:?} next={next_token}",
                drafts,
                &ids[..=mm]
            );
        }
        let accepted_len = a + 1;
        // Preserve the accepted-row residual for the next draft chain, then
        // catch up / roll back the MTP K/V and the main model state.
        let r_src = self.ws_view(a).r;
        self.be
            .copy_d2d_async(m.spec_r, r_src, m.hc_dim * 4)
            .map_err(|e| format!("copy spec_r: {e}"))?;
        self.bar()?;
        let old_ple_head = s.ple_head;
        if a < mm {
            self.mtp_snap_restore(a)?;
        }
        for r in 0..a {
            let r_in = self.ws_view(r).r;
            self.mtp_cell_run(x[r + 1], r_in, old_pos + r, false, r)?;
        }
        s.tokens.extend_from_slice(&x[..accepted_len]);
        s.pos = old_pos + accepted_len;
        s.last_token = Some(x[a]);
        if cfg.ple_layer.is_some() {
            let state_len = (cfg.ple_conv_kernel.max(1) - 1).max(1) * cfg.ple_dilation;
            s.ple_head = (old_ple_head + accepted_len) % state_len;
        }
        m.cursor.set(old_pos + a);
        self.mtp_bump_tokens(accepted_len);
        if timing {
            self.be.sync_inner().map_err(|e| e.to_string())?;
            eprintln!(
                "[mtp-t] pos={old_pos} a={a}/{mm} draft={d_draft:.2} verify={d_verify:.2} commit={:.2}",
                t_verify.elapsed().as_secs_f64() * 1e3 - d_verify
            );
        }
        Ok(SpecStepOut { emitted: x[..accepted_len].to_vec(), next_token })
    }
}
