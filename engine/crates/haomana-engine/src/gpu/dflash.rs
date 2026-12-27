//! DFlash2 block-parallel draft model.
//!
//! The checkpoint is the 5-layer BF16 draft for Qwen4-35B-A3B:
//!   * target taps at layers [19,23,27,31,35] (+1 -> input of layer
//!     20/24/28/32/36) are fused by `fc` [2048, 10240] + RMSNorm, then
//!     projected into the draft K/V cache at those positions;
//!   * a block of `[anchor, MASK, ...]` tokens runs through 5 GQA layers
//!     (dynamic 2-tap conv + SwiGLU MLP);
//!   * the target LM head scores proposal rows 1..block-1, and the selector
//!     lattice (rank-256 predecessor/successor codebooks) picks the greedy
//!     draft chain.
//!
//! The whole block forward (embedding upload, 5 layers, target LM head) runs
//! on the GPU as one command sequence with a single sync; only the selector
//! greedy chain runs on the host.  Linears are quantized to Q8_0 at load time
//! (or kept BF16 with `HAOMANA_DFLASH_QUANT=bf16`); the draft KV ring lives
//! in device VRAM and the target-tap injection is GPU-side too.

use super::*;
use crate::weight::Weight;
use haomana_gguf::dequant::bf16_to_f32;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const DF_TAPS: usize = 5;
const DF_KV_WINDOW: usize = 2048;
/// Prefill chunk rows the tap capture buffer must hold.
const DF_TAP_CAP: usize = 64;
/// Maximum block rows for the draft model (trained block_size = 8).
const DF_BLOCK_MAX: usize = 8;

pub(crate) struct DflashDev {
    pub(crate) n: usize,
    pub(crate) hc_dim: usize,
    pub(crate) vocab: usize,
    pub(crate) block: usize,
    pub(crate) n_layer: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    ffn: usize,
    rank: usize,
    top_k: usize,
    group: usize,
    conv_k: usize,
    eps: f32,
    mask_token: i32,
    logit_scale: f32,
    pub(crate) tap_layers: [usize; DF_TAPS],

    fc: DevWeight,
    hidden_norm: u64,
    final_norm: u64,
    rope_inv_dev: u64,
    layers: Vec<DFLayer>,
    sel_hidden: Vec<u16>,
    prev_code: Vec<u16>,
    next_code: Vec<u16>,

    // device activation scratch + KV rings (sliding window 2048)
    s: DfScratch,
    k_cache: u64,
    v_cache: u64,
    head_logits: u64,

    kv_valid: Cell<usize>,
    injected_pos: Cell<usize>,

    // target tap capture
    tap_pinned: u64,
    pub(crate) last_taps: RefCell<Vec<f32>>,
    pub(crate) last_rows: Cell<usize>,
    /// Per-draft confidence signals of the last `draft_block`:
    /// (selector score margin, target head top1-top2 logit gap, chosen rank
    /// in the target head candidates). Used to decide how many drafts to verify.
    pub(crate) last_conf: RefCell<Vec<(f32, f32, u32)>>,

    started: Cell<bool>,
    stats: RefCell<DflashStats>,
    pub(crate) bytes: usize,
}

struct DFLayer {
    q: DevWeight,
    k: DevWeight,
    v: DevWeight,
    o: DevWeight,
    gate: DevWeight,
    up: DevWeight,
    down: DevWeight,
    attn_proj: DevWeight,
    mlp_proj: DevWeight,
    input_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    attn_base: u64,
    mlp_base: u64,
}

/// Device scratch offsets for up to `DF_BLOCK_MAX` rows.
#[derive(Clone, Copy)]
struct DfScratch {
    x: u64,
    normed: u64,
    dyn_a: u64,
    conv_in: u64,
    q: u64,
    k: u64,
    v: u64,
    attn: u64,
    o: u64,
    gate: u64,
    up: u64,
    act: u64,
    h: u64,
    feats: u64,
}

#[derive(Default, Clone, Copy)]
pub(crate) struct DflashStats {
    pub rounds: u64,
    pub drafts: u64,
    pub accepted: u64,
    pub emitted: u64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub inject_ms: f64,
}

impl DflashStats {
    pub(crate) fn summary(&self) -> String {
        let al = if self.rounds > 0 {
            self.emitted as f64 / self.rounds as f64
        } else {
            0.0
        };
        let acc = if self.drafts > 0 {
            self.accepted as f64 / self.drafts as f64
        } else {
            0.0
        };
        format!(
            "rounds={} accepted={}/{} ({:.1}%) AL={:.2} draft_ms/round={:.1} verify_ms/round={:.1} inject_ms/round={:.1}",
            self.rounds,
            self.accepted,
            self.drafts,
            100.0 * acc,
            al,
            self.draft_ms / self.rounds.max(1) as f64,
            self.verify_ms / self.rounds.max(1) as f64,
            self.inject_ms / self.rounds.max(1) as f64,
        )
    }
}

fn truthy(v: &str) -> bool {
    !matches!(v.trim(), "0" | "false" | "off" | "")
}

/// Resolve the DFlash directory from `--dflash`, `HAOMANA_DFLASH_DIR` or
/// `HAOMANA_DFLASH=1` (uses the sibling `Qwen4-35B-A3B-Dflash2` directory).
pub fn resolve_dflash_dir(trunk: &Path, flag: bool) -> Option<PathBuf> {
    if let Ok(v) = std::env::var("HAOMANA_DFLASH") {
        if !truthy(&v) {
            return None;
        }
    }
    if let Ok(d) = std::env::var("HAOMANA_DFLASH_DIR") {
        let d = d.trim();
        if !d.is_empty() {
            return Some(PathBuf::from(d));
        }
    }
    if flag {
        // explicit CLI flag without a directory: try a few conventional spots
        let candidates = [
            PathBuf::from("models/Qwen4-35B-A3B-Dflash2"),
            trunk.parent().map(|p| p.join("Qwen4-35B-A3B-Dflash2")).unwrap_or_default(),
            trunk.parent().map(|p| p.join("dflash2")).unwrap_or_default(),
        ];
        for c in candidates {
            if !c.as_os_str().is_empty() && c.join("model.safetensors").is_file() {
                return Some(c);
            }
        }
    }
    None
}

// ---------------------------------------------------------------- safetensors

struct StFile {
    buf: Vec<u8>,
    base: usize,
    map: HashMap<String, (usize, usize)>,
}

impl StFile {
    fn open(path: &Path) -> Result<Self, String> {
        let buf = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if buf.len() < 8 {
            return Err("safetensors: short file".into());
        }
        let hlen = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
        if 8 + hlen > buf.len() {
            return Err("safetensors: bad header length".into());
        }
        let header: serde_json::Value =
            serde_json::from_slice(&buf[8..8 + hlen]).map_err(|e| format!("safetensors header: {e}"))?;
        let obj = header.as_object().ok_or_else(|| "safetensors: header not object".to_string())?;
        let base = 8 + hlen;
        let mut map = HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let offs = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("safetensors: {k} missing data_offsets"))?;
            let a = offs[0].as_u64().ok_or("bad offset")? as usize;
            let b = offs[1].as_u64().ok_or("bad offset")? as usize;
            if b < a || base + b > buf.len() {
                return Err(format!("safetensors: {k} range out of bounds"));
            }
            map.insert(k.clone(), (base + a, b - a));
        }
        Ok(StFile { buf, base, map })
    }

    fn get(&self, name: &str) -> Result<&[u8], String> {
        let &(off, len) = self
            .map
            .get(name)
            .ok_or_else(|| format!("dflash safetensors missing {name}"))?;
        Ok(&self.buf[off..off + len])
    }
}

// ---------------------------------------------------------------- small math

pub(super) fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x00800000;
        let shift = (14 - e) as u32;
        let mut half = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half & 1) != 0) {
            half += 1;
        }
        return sign | half;
    }
    let half = (((e as u32) << 10) as u16) | ((mant >> 13) as u16);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0) {
        return sign | half.wrapping_add(1);
    }
    sign | half
}

fn dot_bf16_row(row: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = x.len().min(row.len());
    let mut i = 0;
    while i + 8 <= n {
        for j in 0..8 {
            acc[j] += bf16_to_f32(row[i + j]) * x[i + j];
        }
        i += 8;
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    while i < n {
        s += bf16_to_f32(row[i]) * x[i];
        i += 1;
    }
    s
}

fn top_k_logits(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    // sorted descending by logit, ties prefer smaller token id
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k);
    for (i, &v) in row.iter().enumerate() {
        if best.len() == k {
            let last = best[k - 1];
            if v < last.0 || (v == last.0 && (i as u32) > last.1) {
                continue;
            }
        }
        let mut pos = best.len();
        while pos > 0 {
            let (pv, pi) = best[pos - 1];
            if v > pv || (v == pv && (i as u32) < pi) {
                pos -= 1;
            } else {
                break;
            }
        }
        best.insert(pos, (v, i as u32));
        if best.len() > k {
            best.pop();
        }
    }
    best.into_iter().map(|(v, i)| (i, v)).collect()
}

// ---------------------------------------------------------------- loading

fn upload_linear(
    be: &L0Backend,
    raw: &[u8],
    n: usize,
    k: usize,
    q8: bool,
    bytes: &mut usize,
) -> Result<DevWeight, String> {
    if raw.len() != n * k * 2 {
        return Err(format!("dflash linear: bytes {} != {}x{}x2", raw.len(), n, k));
    }
    if !q8 {
        let ptr = be.alloc_device(raw.len()).map_err(|e| format!("alloc dflash w: {e}"))?;
        be.copy_h2d(ptr, raw.as_ptr(), raw.len()).map_err(|e| format!("h2d dflash w: {e}"))?;
        *bytes += raw.len();
        return Ok(DevWeight { ptr, ty: 30, k, n, row_bytes: k * 2, xmx_ptr: 0 });
    }
    if k % 32 != 0 {
        return Err(format!("dflash q8: k={k} not multiple of 32"));
    }
    let rb = (k / 32) * 34;
    let mut q = vec![0u8; n * rb];
    for r in 0..n {
        for b in 0..k / 32 {
            let src = (r * k + b * 32) * 2;
            let mut vals = [0f32; 32];
            let mut amax = 0f32;
            for i in 0..32 {
                let u = u16::from_le_bytes([raw[src + i * 2], raw[src + i * 2 + 1]]);
                let v = bf16_to_f32(u);
                vals[i] = v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let doff = r * rb + b * 34;
            let dh = f32_to_f16(d);
            q[doff] = dh as u8;
            q[doff + 1] = (dh >> 8) as u8;
            let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
            for i in 0..32 {
                let mut qi = (vals[i] * inv).round() as i32;
                qi = qi.clamp(-127, 127);
                q[doff + 2 + i] = (qi as i8) as u8;
            }
        }
    }
    let ptr = be.alloc_device(q.len()).map_err(|e| format!("alloc dflash q8 w: {e}"))?;
    be.copy_h2d(ptr, q.as_ptr(), q.len()).map_err(|e| format!("h2d dflash q8 w: {e}"))?;
    *bytes += q.len();
    Ok(DevWeight { ptr, ty: 8, k, n, row_bytes: rb, xmx_ptr: 0 })
}

fn upload_f32(be: &L0Backend, v: &[f32], bytes: &mut usize) -> Result<u64, String> {
    let ptr = be.alloc_device(v.len() * 4).map_err(|e| format!("alloc dflash param: {e}"))?;
    be.copy_h2d(ptr, v.as_ptr() as *const u8, v.len() * 4)
        .map_err(|e| format!("h2d dflash param: {e}"))?;
    *bytes += v.len() * 4;
    Ok(ptr)
}

fn f32_vec_from_bf16(raw: &[u8], what: &str) -> Result<Vec<f32>, String> {
    if raw.len() % 2 != 0 {
        return Err(format!("dflash {what}: odd bf16 length"));
    }
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

fn u16_vec_from_bf16(raw: &[u8], what: &str) -> Result<Vec<u16>, String> {
    if raw.len() % 2 != 0 {
        return Err(format!("dflash {what}: odd bf16 length"));
    }
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

pub(crate) fn load_dflash(
    be: &L0Backend,
    cfg: &crate::ModelConfig,
    hc_dim: usize,
    dir: &Path,
) -> Result<(DflashDev, usize), String> {
    let st = StFile::open(&dir.join("model.safetensors"))?;
    let cfg_txt = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("read dflash config: {e}"))?;
    let cj: serde_json::Value = serde_json::from_str(&cfg_txt).map_err(|e| format!("parse dflash config: {e}"))?;
    let dcfg = cj.get("dflash_config").cloned().unwrap_or(serde_json::Value::Null);
    let arr = |name: &str, d: usize| -> usize {
        cj.get(name)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .or_else(|| dcfg.get(name).and_then(|v| v.as_u64()).map(|v| v as usize))
            .unwrap_or(d)
    };
    let n = cfg.hidden_size;
    let n_layer = arr("num_hidden_layers", 5);
    let n_head = arr("num_attention_heads", 16);
    let n_kv = arr("num_key_value_heads", 2);
    let hd = arr("head_dim", 128);
    let ffn = arr("intermediate_size", 6144);
    let eps = cj.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
    let rope_theta = cj.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(1e7) as f32;
    let block_cfg = arr("block_size", 8);
    let rank = arr("selector_rank", 256);
    let top_k = arr("selector_top_k", 16);
    let group = arr("conv_group_size", 16);
    let conv_k = arr("conv_kernel_size", 2);
    let mask_token = arr("mask_token_id", 248077) as i32;
    let logit_scale = arr("output_multiplier", 1) as f32;
    let logit_scale = cj
        .get("dflash_config")
        .and_then(|v| v.get("output_multiplier"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(logit_scale);
    // Default block=3 (2 drafts, 3-row verify window): each verify row costs
    // ~30 ms (MoE CPU misses + staging scale with the window), so a shorter
    // window with fewer accepted drafts per round beats the trained block 8
    // (measured 33-41 vs 41-54 ms/token on short prompts); env can restore 2..8.
    let block = std::env::var("HAOMANA_DFLASH_BLOCK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(3usize.min(block_cfg).min(DF_BLOCK_MAX))
        .clamp(2, DF_BLOCK_MAX.min(block_cfg));

    let mut tap_layers = [0usize; DF_TAPS];
    let tids = dcfg
        .get("target_layer_ids")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "dflash config: missing target_layer_ids".to_string())?;
    if tids.len() != DF_TAPS {
        return Err(format!("dflash: expected {DF_TAPS} target layers, got {}", tids.len()));
    }
    for (i, v) in tids.iter().enumerate() {
        // HF ids are layer-output indices; llama.cpp conversion adds +1 and
        // extracts `t_layer_inp` before that layer.
        tap_layers[i] = v.as_u64().ok_or("dflash target layer")? as usize + 1;
    }

    let q8 = std::env::var("HAOMANA_DFLASH_QUANT")
        .map(|v| v.trim() != "bf16")
        .unwrap_or(true);
    let mut bytes = 0usize;

    let fc = upload_linear(be, st.get("fc.weight")?, n, DF_TAPS * n, q8, &mut bytes)?;
    let hidden_norm =
        upload_f32(be, &f32_vec_from_bf16(st.get("hidden_norm.weight")?, "hidden_norm")?, &mut bytes)?;
    let final_norm = upload_f32(be, &f32_vec_from_bf16(st.get("norm.weight")?, "norm")?, &mut bytes)?;
    let rope_inv: Vec<f32> = (0..hd / 2)
        .map(|i| rope_theta.powf(-(2.0 * i as f32) / hd as f32))
        .collect();
    let rope_inv_dev = upload_f32(be, &rope_inv, &mut bytes)?;

    let mut layers = Vec::with_capacity(n_layer);
    for l in 0..n_layer {
        let nm = |s: &str| format!("layers.{l}.{s}");
        let attn_base = f32_vec_from_bf16(st.get(&nm("attention_conv.base_kernel"))?, "attn base")?;
        let mlp_base = f32_vec_from_bf16(st.get(&nm("mlp_conv.base_kernel"))?, "mlp base")?;
        if attn_base.len() != 2 * conv_k * n || mlp_base.len() != 2 * conv_k * n {
            return Err(format!("dflash L{l}: base kernel size {}", attn_base.len()));
        }
        let lay = DFLayer {
            q: upload_linear(be, st.get(&nm("self_attn.q_proj.weight"))?, n_head * hd, n, q8, &mut bytes)?,
            k: upload_linear(be, st.get(&nm("self_attn.k_proj.weight"))?, n_kv * hd, n, q8, &mut bytes)?,
            v: upload_linear(be, st.get(&nm("self_attn.v_proj.weight"))?, n_kv * hd, n, q8, &mut bytes)?,
            o: upload_linear(be, st.get(&nm("self_attn.o_proj.weight"))?, n, n_head * hd, q8, &mut bytes)?,
            gate: upload_linear(be, st.get(&nm("mlp.gate_proj.weight"))?, ffn, n, q8, &mut bytes)?,
            up: upload_linear(be, st.get(&nm("mlp.up_proj.weight"))?, ffn, n, q8, &mut bytes)?,
            down: upload_linear(be, st.get(&nm("mlp.down_proj.weight"))?, n, ffn, q8, &mut bytes)?,
            attn_proj: upload_linear(be, st.get(&nm("attention_conv.kernel_projection.weight"))?, 2 * conv_k * (n / group), n, q8, &mut bytes)?,
            mlp_proj: upload_linear(be, st.get(&nm("mlp_conv.kernel_projection.weight"))?, 2 * conv_k * (n / group), n, q8, &mut bytes)?,
            input_norm: upload_f32(be, &f32_vec_from_bf16(st.get(&nm("input_layernorm.weight"))?, "input_layernorm")?, &mut bytes)?,
            post_norm: upload_f32(be, &f32_vec_from_bf16(st.get(&nm("post_attention_layernorm.weight"))?, "post_attention_layernorm")?, &mut bytes)?,
            q_norm: upload_f32(be, &f32_vec_from_bf16(st.get(&nm("self_attn.q_norm.weight"))?, "q_norm")?, &mut bytes)?,
            k_norm: upload_f32(be, &f32_vec_from_bf16(st.get(&nm("self_attn.k_norm.weight"))?, "k_norm")?, &mut bytes)?,
            attn_base: upload_f32(be, &attn_base, &mut bytes)?,
            mlp_base: upload_f32(be, &mlp_base, &mut bytes)?,
        };
        layers.push(lay);
    }

    let sel_hidden = u16_vec_from_bf16(st.get("candidate_selector.hidden_projection.weight")?, "sel_hidden")?;
    let prev_code = u16_vec_from_bf16(st.get("candidate_selector.predecessor_codebook")?, "prev_code")?;
    let next_code = u16_vec_from_bf16(st.get("candidate_selector.successor_codebook")?, "next_code")?;
    if sel_hidden.len() != rank * n {
        return Err(format!("dflash: selector hidden len {} != {rank}x{n}", sel_hidden.len()));
    }
    let vocab = cfg.vocab_size;
    if prev_code.len() < vocab * rank || next_code.len() < vocab * rank {
        return Err(format!("dflash: codebook len {} < {vocab}x{rank}", prev_code.len()));
    }
    // Free the 790 MB safetensors buffer after extracting codebooks + uploads.
    let prev_code = prev_code[..vocab * rank].to_vec();
    let next_code = next_code[..vocab * rank].to_vec();
    drop(st);

    // Device activation scratch for up to DF_BLOCK_MAX rows.
    let align = 256usize;
    let mut cur = 0usize;
    let mut take = |floats: usize| -> usize {
        let o = cur;
        cur += ((floats * 4 + align - 1) / align) * align;
        o
    };
    let dyn_w = 2 * conv_k * (n / group);
    let o_x = take(DF_BLOCK_MAX * n);
    let o_normed = take(DF_BLOCK_MAX * n);
    let o_dyn = take(DF_BLOCK_MAX * dyn_w);
    let o_conv_in = take(DF_BLOCK_MAX * n);
    let o_q = take(DF_BLOCK_MAX * n_head * hd);
    let o_k = take(DF_BLOCK_MAX * n_kv * hd);
    let o_v = take(DF_BLOCK_MAX * n_kv * hd);
    let o_attn = take(DF_BLOCK_MAX * n_head * hd);
    let o_o = take(DF_BLOCK_MAX * n);
    let o_gate = take(DF_BLOCK_MAX * ffn);
    let o_up = take(DF_BLOCK_MAX * ffn);
    let o_act = take(DF_BLOCK_MAX * ffn);
    let o_h = take(DF_BLOCK_MAX * n);
    let o_feats = take(DF_BLOCK_MAX * DF_TAPS * n);
    let scratch_base = be.alloc_device(cur.max(1)).map_err(|e| format!("alloc dflash scratch: {e}"))?;
    bytes += cur;
    let s = DfScratch {
        x: scratch_base + o_x as u64,
        normed: scratch_base + o_normed as u64,
        dyn_a: scratch_base + o_dyn as u64,
        conv_in: scratch_base + o_conv_in as u64,
        q: scratch_base + o_q as u64,
        k: scratch_base + o_k as u64,
        v: scratch_base + o_v as u64,
        attn: scratch_base + o_attn as u64,
        o: scratch_base + o_o as u64,
        gate: scratch_base + o_gate as u64,
        up: scratch_base + o_up as u64,
        act: scratch_base + o_act as u64,
        h: scratch_base + o_h as u64,
        feats: scratch_base + o_feats as u64,
    };

    // Draft KV rings for all layers on device (sliding window 2048).
    let kv_bytes = n_layer * DF_KV_WINDOW * n_kv * hd * 4;
    let k_cache = be.alloc_device(kv_bytes).map_err(|e| format!("alloc dflash k ring: {e}"))?;
    let v_cache = be.alloc_device(kv_bytes).map_err(|e| format!("alloc dflash v ring: {e}"))?;
    bytes += 2 * kv_bytes;

    let head_logits_bytes = (DF_BLOCK_MAX - 1) * vocab * 4;
    let head_logits = be
        .alloc_device(head_logits_bytes)
        .map_err(|e| format!("alloc dflash head_logits: {e}"))?;
    bytes += head_logits_bytes;

    let tap_bytes = DF_TAP_CAP * DF_TAPS * hc_dim * 4;
    let tap_pinned = be.alloc_host_pinned(tap_bytes).map_err(|e| format!("alloc dflash tap pinned: {e}"))?;

    let dev = DflashDev {
        n,
        hc_dim,
        vocab,
        block,
        n_layer,
        n_head,
        n_kv,
        hd,
        ffn,
        rank,
        top_k,
        group,
        conv_k,
        eps,
        mask_token,
        logit_scale,
        tap_layers,
        fc,
        hidden_norm,
        final_norm,
        rope_inv_dev,
        layers,
        sel_hidden,
        prev_code,
        next_code,
        s,
        k_cache,
        v_cache,
        head_logits,
        kv_valid: Cell::new(0),
        injected_pos: Cell::new(0),
        tap_pinned,
        last_taps: RefCell::new(Vec::new()),
        last_rows: Cell::new(0),
        last_conf: RefCell::new(Vec::new()),
        started: Cell::new(false),
        stats: RefCell::new(DflashStats::default()),
        bytes,
    };
    Ok((dev, bytes))
}

// ---------------------------------------------------------------- compute

impl DflashDev {
    pub(crate) fn reset_state(&self) {
        self.kv_valid.set(0);
        self.injected_pos.set(0);
        self.started.set(false);
    }

    fn tap_index(&self, layer: usize) -> Option<usize> {
        self.tap_layers.iter().position(|&l| l == layer)
    }

    pub(crate) fn capture_tap_enabled(&self, layer: usize) -> bool {
        self.tap_index(layer).is_some()
    }

    pub(crate) fn capture_tap_copies(
        &self,
        be: &L0Backend,
        layer: usize,
        wsbs: &[Ws],
        m: usize,
    ) -> Result<(), String> {
        let ti = self.tap_index(layer).ok_or_else(|| format!("dflash: layer {layer} is not a tap"))?;
        let hc_dim = self.hc_dim;
        for b in 0..m.min(DF_TAP_CAP) {
            let off = self.tap_pinned + (((ti * DF_TAP_CAP + b) * hc_dim) as u64) * 4;
            be.copy_d2h_async(off as *mut u8, wsbs[b].r, hc_dim * 4)
                .map_err(|e| format!("dflash tap copy L{layer} row {b}: {e}"))?;
        }
        Ok(())
    }

    pub(crate) fn capture_tap_single(&self, be: &L0Backend, layer: usize, r_ptr: u64) -> Result<(), String> {
        let ti = self.tap_index(layer).ok_or_else(|| format!("dflash: layer {layer} is not a tap"))?;
        let off = self.tap_pinned + (((ti * DF_TAP_CAP) * self.hc_dim) as u64) * 4;
        be.copy_d2h_async(off as *mut u8, r_ptr, self.hc_dim * 4)
            .map_err(|e| format!("dflash tap copy L{layer}: {e}"))?;
        Ok(())
    }

    /// Average the hc residual streams from the pinned tap buffer into
    /// `last_taps` with layout `[DF_TAPS][m][n]`.  Caller must have synced.
    pub(crate) fn finish_taps(&self, m: usize) -> Result<(), String> {
        let m = m.min(DF_TAP_CAP);
        let hc = self.hc_dim / self.n;
        let mut out = self.last_taps.borrow_mut();
        out.resize(DF_TAPS * m * self.n, 0.0);
        unsafe {
            let all = std::slice::from_raw_parts(
                self.tap_pinned as *const f32,
                DF_TAP_CAP * DF_TAPS * self.hc_dim,
            );
            for t in 0..DF_TAPS {
                for b in 0..m {
                    let off = (t * DF_TAP_CAP + b) * self.hc_dim;
                    let dst = &mut out[(t * m + b) * self.n..(t * m + b + 1) * self.n];
                    for d in 0..self.n {
                        let mut s = 0f32;
                        for c in 0..hc {
                            s += all[off + c * self.n + d];
                        }
                        dst[d] = s / hc as f32;
                    }
                }
            }
        }
        self.last_rows.set(m);
        Ok(())
    }

    fn gemm_dev(
        &self,
        be: &L0Backend,
        w: &DevWeight,
        x_dev: u64,
        y_dev: u64,
        m: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        let name = match w.ty {
            30 => "hm_df_gemv_bf16",
            8 => "hm_df_gemv_q8",
            t => return Err(format!("dflash: unsupported weight type {t}")),
        };
        let grid = w.n.div_ceil(16).max(1) as u32;
        be.launch_wg(
            name,
            &[
                KernelArg::Ptr(y_dev),
                KernelArg::Ptr(x_dev),
                KernelArg::Ptr(w.ptr),
                KernelArg::U32(w.n as u32),
                KernelArg::U32(w.k as u32),
                KernelArg::U32(0),
                KernelArg::F32(0.0),
                KernelArg::U32(m as u32),
                KernelArg::U32(x_stride as u32),
                KernelArg::U32(y_stride as u32),
            ],
            [grid, 1, 1],
            256,
        )
        .map_err(|e| format!("dflash {name}: {e}"))
    }

    /// Run the DFlash2 draft block at target position `pos` (anchor token is
    /// the pending token at `pos`), returning `block-1` draft tokens.
    pub(crate) fn draft_block(
        &self,
        model: &GpuModel,
        pending: i32,
        pos: usize,
    ) -> Result<Vec<i32>, String> {
        let be = &model.be;
        let n = self.n;
        let block = self.block;
        let m = block;
        if m > DF_BLOCK_MAX {
            return Err(format!("dflash: block {m} exceeds {DF_BLOCK_MAX}"));
        }
        let prof = std::env::var_os("HAOMANA_DFLASH_PROF").is_some();
        let t_start = Instant::now();
        let emb_w = Weight::new(&model.model.g, "token_embd.weight")?;
        let mut x = vec![0f32; m * n];
        let mut emb = vec![0f32; n];
        for r in 0..m {
            let tok = if r == 0 { pending } else { self.mask_token };
            if tok < 0 || tok as usize >= emb_w.nrows {
                return Err(format!("dflash: token {tok} outside vocab {}", emb_w.nrows));
            }
            emb_w.dequant_row(tok as usize, &mut emb)?;
            x[r * n..(r + 1) * n].copy_from_slice(&emb);
        }
        be.copy_h2d_async(self.s.x, x.as_ptr() as *const u8, m * n * 4)
            .map_err(|e| format!("dflash h2d emb: {e}"))?;
        be.append_barrier().map_err(|e| e.to_string())?;

        let nh = self.n_head;
        let nkv = self.n_kv;
        let hd = self.hd;
        let ffn = self.ffn;
        let causal = std::env::var_os("HAOMANA_DFLASH_NONCAUSAL").is_none();
        let kv_valid_now = (pos + m).min(DF_KV_WINDOW);
        let s = &self.s;
        let conv_grid = [
            (m * n).div_ceil(256).max(1) as u32,
            1,
            1,
        ];
        for l in 0..self.n_layer {
            let lay = &self.layers[l];
            be.launch_wg(
                "hm_df_rmsnorm",
                &[
                    KernelArg::Ptr(s.normed),
                    KernelArg::Ptr(s.x),
                    KernelArg::Ptr(lay.input_norm),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::F32(self.eps),
                ],
                [m as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("dflash rmsnorm L{l}: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            self.gemm_dev(be, &lay.attn_proj, s.normed, s.dyn_a, m, n, lay.attn_proj.n)?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_conv",
                &[
                    KernelArg::Ptr(s.conv_in),
                    KernelArg::Ptr(0),
                    KernelArg::Ptr(s.normed),
                    KernelArg::Ptr(s.dyn_a),
                    KernelArg::Ptr(lay.attn_base),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(self.group as u32),
                    KernelArg::U32(self.conv_k as u32),
                    KernelArg::U32(0),
                    KernelArg::U32(0),
                ],
                conv_grid,
                256,
            )
            .map_err(|e| format!("dflash conv L{l} attn0: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            self.gemm_dev(be, &lay.q, s.conv_in, s.q, m, n, nh * hd)?;
            self.gemm_dev(be, &lay.k, s.conv_in, s.k, m, n, nkv * hd)?;
            self.gemm_dev(be, &lay.v, s.conv_in, s.v, m, n, nkv * hd)?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_qkv_rope",
                &[
                    KernelArg::Ptr(s.q),
                    KernelArg::Ptr(s.k),
                    KernelArg::Ptr(s.v),
                    KernelArg::Ptr(lay.q_norm),
                    KernelArg::Ptr(lay.k_norm),
                    KernelArg::Ptr(self.rope_inv_dev),
                    KernelArg::Ptr(self.k_cache),
                    KernelArg::Ptr(self.v_cache),
                    KernelArg::U32(nh as u32),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(pos as u32),
                    KernelArg::U32(l as u32),
                    KernelArg::U32(DF_KV_WINDOW as u32),
                    KernelArg::F32(self.eps),
                ],
                [m as u32, (nh + nkv) as u32, 1],
                hd as u32,
            )
            .map_err(|e| format!("dflash qkv_rope L{l}: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_attn",
                &[
                    KernelArg::Ptr(s.attn),
                    KernelArg::Ptr(s.q),
                    KernelArg::Ptr(self.k_cache),
                    KernelArg::Ptr(self.v_cache),
                    KernelArg::U32(nh as u32),
                    KernelArg::U32(nkv as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(pos as u32),
                    KernelArg::U32(l as u32),
                    KernelArg::U32(DF_KV_WINDOW as u32),
                    KernelArg::U32(kv_valid_now as u32),
                    KernelArg::U32(if causal { 1 } else { 0 }),
                ],
                [m as u32, nh as u32, 1],
                32,
            )
            .map_err(|e| format!("dflash attn L{l}: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            self.gemm_dev(be, &lay.o, s.attn, s.o, m, nh * hd, n)?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_conv",
                &[
                    KernelArg::Ptr(s.x),
                    KernelArg::Ptr(s.x),
                    KernelArg::Ptr(s.o),
                    KernelArg::Ptr(s.dyn_a),
                    KernelArg::Ptr(lay.attn_base),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(self.group as u32),
                    KernelArg::U32(self.conv_k as u32),
                    KernelArg::U32(1),
                    KernelArg::U32(1),
                ],
                conv_grid,
                256,
            )
            .map_err(|e| format!("dflash conv L{l} attn1: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            // FFN
            be.launch_wg(
                "hm_df_rmsnorm",
                &[
                    KernelArg::Ptr(s.normed),
                    KernelArg::Ptr(s.x),
                    KernelArg::Ptr(lay.post_norm),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::F32(self.eps),
                ],
                [m as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("dflash rmsnorm L{l} post: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            self.gemm_dev(be, &lay.mlp_proj, s.normed, s.dyn_a, m, n, lay.mlp_proj.n)?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_conv",
                &[
                    KernelArg::Ptr(s.conv_in),
                    KernelArg::Ptr(0),
                    KernelArg::Ptr(s.normed),
                    KernelArg::Ptr(s.dyn_a),
                    KernelArg::Ptr(lay.mlp_base),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(self.group as u32),
                    KernelArg::U32(self.conv_k as u32),
                    KernelArg::U32(0),
                    KernelArg::U32(0),
                ],
                conv_grid,
                256,
            )
            .map_err(|e| format!("dflash conv L{l} mlp0: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            self.gemm_dev(be, &lay.gate, s.conv_in, s.gate, m, n, ffn)?;
            self.gemm_dev(be, &lay.up, s.conv_in, s.up, m, n, ffn)?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_swiglu",
                &[
                    KernelArg::Ptr(s.act),
                    KernelArg::Ptr(s.gate),
                    KernelArg::Ptr(s.up),
                    KernelArg::U64((m * ffn) as u64),
                ],
                [((m * ffn).div_ceil(256).max(1)) as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("dflash swiglu L{l}: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            self.gemm_dev(be, &lay.down, s.act, s.o, m, ffn, n)?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_conv",
                &[
                    KernelArg::Ptr(s.x),
                    KernelArg::Ptr(s.x),
                    KernelArg::Ptr(s.o),
                    KernelArg::Ptr(s.dyn_a),
                    KernelArg::Ptr(lay.mlp_base),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::U32(self.group as u32),
                    KernelArg::U32(self.conv_k as u32),
                    KernelArg::U32(1),
                    KernelArg::U32(1),
                ],
                conv_grid,
                256,
            )
            .map_err(|e| format!("dflash conv L{l} mlp1: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
        }
        self.kv_valid.set(kv_valid_now);

        // Final norm for all block rows.
        be.launch_wg(
            "hm_df_rmsnorm",
            &[
                KernelArg::Ptr(s.h),
                KernelArg::Ptr(s.x),
                KernelArg::Ptr(self.final_norm),
                KernelArg::U32(n as u32),
                KernelArg::U32(m as u32),
                KernelArg::F32(self.eps),
            ],
            [m as u32, 1, 1],
            256,
        )
        .map_err(|e| format!("dflash rmsnorm final: {e}"))?;
        be.append_barrier().map_err(|e| e.to_string())?;
        if prof {
            be.sync_inner().map_err(|e| e.to_string())?;
        }
        let t_layers = Instant::now();
        let rows = m - 1;
        // Target LM head on rows 1..m-1 in a single launch sharing one weight read.
        let head = &model.head;
        let vocab = self.vocab;
        let x_head = s.h + (n as u64) * 4;
        if head.xmx_ptr != 0 && head.k == n && head.k % 32 == 0 {
            // XMX packed head (Q6_K re-encoded to the Q8 DPAS layout): 8-row
            // DPAS tile covers all draft rows in one launch.
            let grid_n = head.n.div_ceil(16).max(1) as u32;
            let grid_y = rows.div_ceil(8).max(1) as u32;
            be.launch_wg(
                "xmx_q8",
                &[
                    KernelArg::Ptr(x_head),
                    KernelArg::Ptr(head.xmx_ptr),
                    KernelArg::Ptr(self.head_logits),
                    KernelArg::I32(rows as i32),
                    KernelArg::I32(head.n as i32),
                    KernelArg::I32(head.k as i32),
                    KernelArg::I32(n as i32),
                    KernelArg::I32(vocab as i32),
                    KernelArg::I32(0),
                    KernelArg::F32(0.0),
                ],
                [grid_n * grid_y, 1, 1],
                1,
            )
            .map_err(|e| format!("dflash head xmx_q8: {e}"))?;
        } else if head.ty == 14 && head.k == n && head.row_bytes == (head.k >> 8) * 210 {
            let grid = head.n.div_ceil(16).max(1) as u32;
            be.launch_wg(
                "hm_gemv_q6_k_m8",
                &[
                    KernelArg::Ptr(self.head_logits),
                    KernelArg::Ptr(x_head),
                    KernelArg::Ptr(head.ptr),
                    KernelArg::U32(head.n as u32),
                    KernelArg::U32(head.k as u32),
                    KernelArg::U32(0),
                    KernelArg::F32(0.0),
                    KernelArg::U32(rows as u32),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(vocab as u32),
                ],
                [grid, 1, 1],
                256,
            )
            .map_err(|e| format!("dflash head q6_k_m8: {e}"))?;
        } else {
            let head2 = head.clone();
            for r in 0..rows {
                model.enqueue_gemv(
                    &head2,
                    x_head + (r * n) as u64 * 4,
                    self.head_logits + (r * vocab) as u64 * 4,
                )?;
            }
        }
        be.append_barrier().map_err(|e| e.to_string())?;
        let mut logits = vec![0f32; rows * vocab];
        let mut h = vec![0f32; m * n];
        be.copy_d2h_async(logits.as_mut_ptr() as *mut u8, self.head_logits, rows * vocab * 4)
            .map_err(|e| format!("dflash d2h head: {e}"))?;
        be.copy_d2h_async(h.as_mut_ptr() as *mut u8, s.h, m * n * 4)
            .map_err(|e| format!("dflash d2h h: {e}"))?;
        be.sync_inner().map_err(|e| e.to_string())?;
        let t_head = Instant::now();

        // selector greedy chain: row candidates + gate projections are
        // independent per row, so evaluate them in parallel and chain on host.
        let rank = self.rank;
        let topk = self.top_k;
        let sel_hidden = self.sel_hidden.as_slice();
        let row_data: Vec<(Vec<(u32, f32)>, Vec<f32>)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let hrow = &h[(r + 1) * n..(r + 2) * n];
                let logit_row = &logits[r * vocab..(r + 1) * vocab];
                let cands = top_k_logits(logit_row, topk);
                let mut gate = vec![0f32; rank];
                for d in 0..rank {
                    gate[d] = dot_bf16_row(&sel_hidden[d * n..(d + 1) * n], hrow);
                }
                (cands, gate)
            })
            .collect();
        let mut drafts = Vec::with_capacity(rows);
        let mut confs = Vec::with_capacity(rows);
        let mut prev_tok = pending;
        let mut cond = vec![0f32; rank];
        for (cands, gate) in row_data.iter() {
            let prev_row = &self.prev_code[prev_tok as usize * rank..(prev_tok as usize + 1) * rank];
            for d in 0..rank {
                cond[d] = bf16_to_f32(prev_row[d]) * gate[d];
            }
            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            let mut second_s = f32::NEG_INFINITY;
            for (k, &(tok, unary)) in cands.iter().enumerate() {
                let row = &self.next_code[tok as usize * rank..(tok as usize + 1) * rank];
                let score = dot_bf16_row(row, &cond) + unary * self.logit_scale;
                if score > best_s || (score == best_s && k < best_k) {
                    second_s = best_s;
                    best_s = score;
                    best_k = k;
                } else if score > second_s {
                    second_s = score;
                }
            }
            let tok = cands[best_k].0 as i32;
            drafts.push(tok);
            let logit_gap = if cands.len() >= 2 {
                cands[0].1 - cands[1].1
            } else {
                0.0
            };
            confs.push((best_s - second_s, logit_gap, best_k as u32));
            prev_tok = tok;
        }
        *self.last_conf.borrow_mut() = confs;
        if prof {
            let total = t_start.elapsed().as_secs_f64() * 1e3;
            let layers = t_layers.duration_since(t_start).as_secs_f64() * 1e3;
            let head = t_head.duration_since(t_layers).as_secs_f64() * 1e3;
            let sel = t_head.elapsed().as_secs_f64() * 1e3;
            eprintln!("[dflash-prof] total={total:.2} emb+layers={layers:.2} head={head:.2} sel={sel:.2}");
        }
        Ok(drafts)
    }

}

// We append the final norm as a separate field via a small extension below:
// (struct fields cannot be conditionally extended, so `final_norm` is declared
// in the main struct above conceptually; see edit note in code.)

impl DflashDev {
    /// Inject target-feature context rows into the device draft KV ring.
    /// `taps` layout: `[DF_TAPS][tap_rows][n]`; rows `0..m_total` are placed
    /// at contiguous positions `pos0..pos0+m_total`, all on the GPU.
    pub(crate) fn inject_taps(
        &self,
        model: &GpuModel,
        taps: &[f32],
        tap_rows: usize,
        pos0: usize,
        m_total: usize,
    ) -> Result<(), String> {
        let be = &model.be;
        let n = self.n;
        let rank_n = DF_TAPS * n;
        let nhd = self.n_kv * self.hd;
        let mut off = 0usize;
        while off < m_total {
            let m = (m_total - off).min(DF_BLOCK_MAX);
            let mut feats = vec![0f32; m * rank_n];
            for j in 0..m {
                let r = off + j;
                for t in 0..DF_TAPS {
                    let src = &taps[(t * tap_rows + r) * n..(t * tap_rows + r + 1) * n];
                    feats[j * rank_n + t * n..j * rank_n + (t + 1) * n].copy_from_slice(src);
                }
            }
            be.copy_h2d_async(self.s.feats, feats.as_ptr() as *const u8, m * rank_n * 4)
                .map_err(|e| format!("dflash h2d feats: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            // fc -> hidden_norm (stored in scratch.o [m, n])
            self.gemm_dev(be, &self.fc, self.s.feats, self.s.o, m, rank_n, n)?;
            be.append_barrier().map_err(|e| e.to_string())?;
            be.launch_wg(
                "hm_df_rmsnorm",
                &[
                    KernelArg::Ptr(self.s.normed),
                    KernelArg::Ptr(self.s.o),
                    KernelArg::Ptr(self.hidden_norm),
                    KernelArg::U32(n as u32),
                    KernelArg::U32(m as u32),
                    KernelArg::F32(self.eps),
                ],
                [m as u32, 1, 1],
                256,
            )
            .map_err(|e| format!("dflash hidden_norm: {e}"))?;
            be.append_barrier().map_err(|e| e.to_string())?;
            let pos_chunk = pos0 + off;
            for l in 0..self.n_layer {
                let lay = &self.layers[l];
                self.gemm_dev(be, &lay.k, self.s.normed, self.s.k, m, n, nhd)?;
                self.gemm_dev(be, &lay.v, self.s.normed, self.s.v, m, n, nhd)?;
                be.append_barrier().map_err(|e| e.to_string())?;
                be.launch_wg(
                    "hm_df_kv_inject",
                    &[
                        KernelArg::Ptr(self.s.k),
                        KernelArg::Ptr(self.s.v),
                        KernelArg::Ptr(lay.k_norm),
                        KernelArg::Ptr(self.rope_inv_dev),
                        KernelArg::Ptr(self.k_cache),
                        KernelArg::Ptr(self.v_cache),
                        KernelArg::U32(self.n_kv as u32),
                        KernelArg::U32(self.hd as u32),
                        KernelArg::U32(m as u32),
                        KernelArg::U32(pos_chunk as u32),
                        KernelArg::U32(l as u32),
                        KernelArg::U32(DF_KV_WINDOW as u32),
                        KernelArg::F32(self.eps),
                    ],
                    [m as u32, self.n_kv as u32, 1],
                    self.hd as u32,
                )
                .map_err(|e| format!("dflash kv_inject L{l}: {e}"))?;
                be.append_barrier().map_err(|e| e.to_string())?;
            }
            be.sync_inner().map_err(|e| e.to_string())?;
            off += m;
        }
        if m_total > 0 {
            let end = pos0 + m_total;
            if self.kv_valid.get() < end.min(DF_KV_WINDOW) {
                self.kv_valid.set(end.min(DF_KV_WINDOW));
            }
            if self.injected_pos.get() < end {
                self.injected_pos.set(end);
            }
        }
        Ok(())
    }

    /// Inject all rows of `last_taps` (prefill chunks).
    pub(crate) fn inject_last_taps(&self, model: &GpuModel, pos0: usize, m: usize) -> Result<(), String> {
        let taps = self.last_taps.borrow().clone();
        self.inject_taps(model, &taps, m, pos0, m)
    }

    /// Inject the accepted prefix rows (0..accepted_len) from the last verify.
    pub(crate) fn inject_accepted(
        &self,
        model: &GpuModel,
        pos0: usize,
        accepted_len: usize,
    ) -> Result<(), String> {
        let tap_rows = self.last_rows.get();
        let taps = self.last_taps.borrow().clone();
        let m = accepted_len.min(tap_rows);
        self.inject_taps(model, &taps, tap_rows, pos0, m)
    }
}

// ---------------------------------------------------------------- spec API

impl GpuModel {
    pub fn dflash_loaded(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_stats_line(&self) -> Option<String> {
        self.dflash.as_ref().map(|d| d.stats.borrow().summary())
    }

    /// Run one DFlash2 draft block at position `pos` (anchor token = pending).
    pub fn dflash_draft_block(&self, pending: i32, pos: usize) -> Result<Vec<i32>, String> {
        let d = self.dflash.as_ref().ok_or_else(|| "DFlash draft not loaded".to_string())?;
        d.draft_block(self, pending, pos)
    }

    pub fn dflash_spec_begin(&self, s: &Session) -> Result<(), String> {
        let d = self.dflash.as_ref().ok_or_else(|| "DFlash draft not loaded".to_string())?;
        if s.pos == 0 {
            return Err("dflash_spec_begin: empty session".into());
        }
        if d.injected_pos.get() != s.pos {
            return Err(format!(
                "dflash_spec_begin: draft KV has {} positions, session has {} (prefix reuse not supported yet)",
                d.injected_pos.get(),
                s.pos
            ));
        }
        d.started.set(true);
        Ok(())
    }

    pub fn dflash_spec_step(&self, s: &mut Session, pending_token: i32) -> Result<SpecStepOut, String> {
        let d = self.dflash.as_ref().ok_or_else(|| "DFlash draft not loaded".to_string())?;
        let cfg = &self.model.cfg;
        let old_pos = s.pos;
        if !d.started.get() {
            self.dflash_spec_begin(s)?;
        }
        if old_pos > d.injected_pos.get() {
            return Err(format!(
                "dflash_spec_step: position {} beyond injected {}",
                old_pos,
                d.injected_pos.get()
            ));
        }
        if old_pos + d.block > self.qsa_max_ctx {
            return Err(format!("dflash_spec_step: position {old_pos} exceeds ctx {}", self.qsa_max_ctx));
        }
        let mut st = *d.stats.borrow();
        let old_ple_head = s.ple_head;
        let state_len = (cfg.ple_conv_kernel.max(1) - 1).max(1) * cfg.ple_dilation;
        let t0 = Instant::now();
        let mut drafts = d.draft_block(self, pending_token, old_pos)?;
        let d_draft = t0.elapsed().as_secs_f64() * 1e3;
        // Adaptive verify window: skip trailing drafts whose selector is not
        // confident (chosen token not the target head top-1, or tiny logit
        // gap). The emit stream stays target-greedy; only wasted verify rows
        // are avoided. HAOMANA_DFLASH_ADAPTIVE=0 disables for A/B.
        let adaptive = std::env::var("HAOMANA_DFLASH_ADAPTIVE")
            .map_or(true, |v| !matches!(v.trim(), "0" | "false" | "off" | ""));
        let conf_gap = std::env::var("HAOMANA_DFLASH_CONF_GAP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0);
        if adaptive && drafts.len() > 1 && drafts.len() <= 3 {
            let conf = d.last_conf.borrow();
            let mut keep = drafts.len();
            for i in 1..drafts.len() {
                let ok = conf
                    .get(i)
                    .map_or(false, |&(_, gap, rank)| rank == 0 && gap >= conf_gap);
                if !ok {
                    keep = i;
                    break;
                }
            }
            if keep < drafts.len() {
                drafts.truncate(keep);
            }
        }
        let mm = drafts.len();
        let t1 = Instant::now();
        let mut d_inject = 0f64;
        let (emitted, next_token, accepted_drafts) = if mm <= 3 {
            // Single 4-row verify window (block <= 4).
            let mut x = Vec::with_capacity(mm + 1);
            x.push(pending_token);
            x.extend_from_slice(&drafts);
            if let Some(mt) = self.mtp.as_ref() {
                mt.snap_active.set(mm);
            }
            let ids_res = self.verify_chunk(s, &x);
            if let Some(mt) = self.mtp.as_ref() {
                mt.snap_active.set(0);
            }
            let ids = ids_res?;
            let mut a = 0usize;
            while a < mm && ids[a] as i32 == drafts[a] {
                a += 1;
            }
            let next_token = ids[a] as i32;
            if std::env::var_os("HAOMANA_DFLASH_DEBUG").is_some() {
                eprintln!(
                    "[dflash] pos={old_pos} accepted={a}/{mm} drafts={:?} ids={:?} next={next_token} conf={:?}",
                    drafts,
                    &ids[..=mm],
                    *d.last_conf.borrow()
                );
            }
            if a < mm {
                if let Some(mt) = self.mtp.as_ref() {
                    let _ = mt;
                    self.mtp_snap_restore(a)?;
                }
            }
            let accepted_len = a + 1;
            let t2 = Instant::now();
            d.inject_accepted(self, old_pos, accepted_len)?;
            d_inject += t2.elapsed().as_secs_f64() * 1e3;
            self.commit_verify_routes(a)?;
            (x[..accepted_len].to_vec(), next_token, a)
        } else if mm == 7 {
            // Block-8 draft: verify in two 4-row phases so the existing
            // 4-token kernels/buffers are reused.
            let x1 = [pending_token, drafts[0], drafts[1], drafts[2]];
            if let Some(mt) = self.mtp.as_ref() {
                mt.snap_active.set(3);
            }
            let ids1_res = self.verify_chunk(s, &x1);
            if let Some(mt) = self.mtp.as_ref() {
                mt.snap_active.set(0);
            }
            let ids1 = ids1_res?;
            let mut a1 = 0usize;
            while a1 < 3 && ids1[a1] as i32 == drafts[a1] {
                a1 += 1;
            }
            if a1 < 3 {
                if std::env::var_os("HAOMANA_DFLASH_DEBUG").is_some() {
                    eprintln!(
                        "[dflash] pos={old_pos} phase1 accepted={a1}/3 ids1={:?} drafts={:?}",
                        ids1, drafts
                    );
                }
                self.mtp_snap_restore(a1)?;
                let accepted_len = a1 + 1;
                let t2 = Instant::now();
                d.inject_accepted(self, old_pos, accepted_len)?;
                d_inject += t2.elapsed().as_secs_f64() * 1e3;
                self.commit_verify_routes(a1)?;
                let mut emitted = Vec::with_capacity(accepted_len);
                emitted.push(pending_token);
                emitted.extend_from_slice(&drafts[..a1]);
                (emitted, ids1[a1] as i32, a1)
            } else if ids1[3] as i32 != drafts[3] {
                if std::env::var_os("HAOMANA_DFLASH_DEBUG").is_some() {
                    eprintln!(
                        "[dflash] pos={old_pos} phase1 all3, d3 mismatch ids1={:?} drafts={:?}",
                        ids1, drafts
                    );
                }
                // Device state already matches the 4 processed rows
                // [pending, d0, d1, d2]; no snapshot restore needed.
                let t2 = Instant::now();
                d.inject_accepted(self, old_pos, 4)?;
                d_inject += t2.elapsed().as_secs_f64() * 1e3;
                self.commit_verify_routes(3)?;
                let mut emitted = Vec::with_capacity(4);
                emitted.push(pending_token);
                emitted.extend_from_slice(&drafts[..3]);
                (emitted, ids1[3] as i32, 3)
            } else {
                // d3 accepted as well: inject phase-1 features first (phase 2
                // overwrites `last_taps`), then verify the remaining 4 rows.
                let t2 = Instant::now();
                d.inject_accepted(self, old_pos, 4)?;
                d_inject += t2.elapsed().as_secs_f64() * 1e3;
                self.commit_verify_routes(3)?;
                let old_len = s.tokens.len();
                s.tokens.extend_from_slice(&x1);
                s.pos = old_pos + 4;
                s.ple_head = (old_ple_head + 4) % state_len;
                let x2 = [drafts[3], drafts[4], drafts[5], drafts[6]];
                if let Some(mt) = self.mtp.as_ref() {
                    mt.snap_active.set(3);
                }
                let ids2_res = self.verify_chunk(s, &x2);
                if let Some(mt) = self.mtp.as_ref() {
                    mt.snap_active.set(0);
                }
                // Restore the temporary session view before propagating any error.
                s.tokens.truncate(old_len);
                s.pos = old_pos;
                s.ple_head = old_ple_head;
                let ids2 = ids2_res?;
                let mut a2 = 0usize;
                while a2 < 3 && ids2[a2] as i32 == drafts[4 + a2] {
                    a2 += 1;
                }
                if std::env::var_os("HAOMANA_DFLASH_DEBUG").is_some() {
                    eprintln!(
                        "[dflash] pos={old_pos} phase2 accepted={}/3 ids1={:?} ids2={:?} drafts={:?}",
                        a2, ids1, ids2, drafts
                    );
                }
                if a2 < 3 {
                    self.mtp_snap_restore(a2)?;
                }
                let t3 = Instant::now();
                d.inject_accepted(self, old_pos + 4, a2 + 1)?;
                d_inject += t3.elapsed().as_secs_f64() * 1e3;
                self.commit_verify_routes(a2)?;
                let mut emitted = Vec::with_capacity(5 + a2);
                emitted.push(pending_token);
                emitted.extend_from_slice(&drafts[..4 + a2]);
                (emitted, ids2[a2] as i32, 4 + a2)
            }
        } else {
            return Err(format!("dflash_spec_step: unsupported draft count {mm}"));
        };
        let d_verify = t1.elapsed().as_secs_f64() * 1e3;
        let accepted_len = emitted.len();
        s.tokens.extend_from_slice(&emitted);
        s.pos = old_pos + accepted_len;
        s.last_token = emitted.last().copied();
        if cfg.ple_layer.is_some() {
            s.ple_head = (old_ple_head + accepted_len) % state_len;
        }
        self.mtp_bump_tokens(accepted_len);
        st.rounds += 1;
        st.drafts += mm as u64;
        st.accepted += accepted_drafts as u64;
        st.emitted += accepted_len as u64;
        st.draft_ms += d_draft;
        st.verify_ms += d_verify;
        st.inject_ms += d_inject;
        *d.stats.borrow_mut() = st;
        Ok(SpecStepOut { emitted, next_token, fallback: false })
    }
}
