//! Session hydration (P2-1): snapshot / restore the complete recurrent state
//! of a GPU session so a long prompt can be resumed without re-running prefill.
//!
//! Saved state:
//!   * host session: pos, tokens, last_token, ple_head, last_r, last prefill logits
//!   * device PLE conv ring
//!   * per GDN layer: conv state + ssm state
//!   * per QSA layer: KV cache rows [0, pos) in the active kv_quant layout,
//!     raw indexer keys, pooled indexer blocks, dead key
//!
//! Derived buffers (bf16 K/V copies `k16`/`v16`, MTP/dflash draft state) are
//! not stored. `k16`/`v16` are repacked lazily on the next sparse prefill.
//! Sessions with an active MTP/DFlash drafter are rejected (the long-context
//! path this feature targets disables MTP automatically); callers fall back
//! to a full prefill on any error, checksum mismatch or fingerprint mismatch.
//!
//! File layout: 64-byte header (magic, version, payload_len, fnv1a checksum,
//! model fingerprint, token count, kv_quant, qsa capacity) + payload
//! (host metadata + device blobs in deterministic layer order). Writes go to
//! `<path>.tmp-<pid>` and are renamed into place atomically after fsync.

use super::*;
use std::fs;
use std::io::Write;
use std::path::Path;

const MAGIC: &[u8; 8] = b"HMSESS01";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 64;

#[derive(Clone, Debug, Default)]
pub struct HydrationStats {
    pub bytes: u64,
    pub tokens: usize,
    pub layers: usize,
    pub io_ms: f64,
    pub kv_cap: usize,
}

fn fnv1a(data: &[u8]) -> u64 {
    // 8-byte word loop (same FNV-1a spirit, ~8x fewer iterations than
    // byte-at-a-time; 400+ MiB payloads are checksummed on every save/load).
    let mut h: u64 = 0xcbf29ce484222325;
    let mut it = data.chunks_exact(8);
    for c in &mut it {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h ^= w;
        h = h.wrapping_mul(0x100000001b3);
    }
    for &b in it.remainder() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_i32(v: &mut Vec<u8>, x: i32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_f32s(v: &mut Vec<u8>, xs: &[f32]) {
    put_u32(v, xs.len() as u32);
    for &x in xs {
        v.extend_from_slice(&x.to_le_bytes());
    }
}

struct Reader<'a> {
    b: &'a [u8],
    o: usize,
}
impl<'a> Reader<'a> {
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.b.get(self.o..self.o + 4).ok_or("truncated u32")?;
        self.o += 4;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64, String> {
        let s = self.b.get(self.o..self.o + 8).ok_or("truncated u64")?;
        self.o += 8;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let out = self.b.get(self.o..self.o + n).ok_or("truncated bytes")?;
        self.o += n;
        Ok(out)
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u32()? as usize;
        if n > (self.b.len() - self.o) / 4 + 1 {
            return Err("truncated f32 vec".into());
        }
        let bytes = self.b.get(self.o..self.o + n * 4).ok_or("truncated f32s")?;
        self.o += n * 4;
        let mut out = Vec::with_capacity(n);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(c.try_into().unwrap()));
        }
        Ok(out)
    }
}

impl GpuModel {
    fn hyd_fp(&self) -> u64 {
        let cfg = &self.model.cfg;
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |x: u64| {
            for i in 0..8 {
                h ^= (x >> (i * 8)) & 0xff;
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(cfg.n_layer as u64);
        mix(cfg.hidden_size as u64);
        mix(cfg.n_head as u64);
        mix(cfg.n_head_kv as u64);
        mix(cfg.head_dim as u64);
        mix(cfg.n_rot as u64);
        mix(cfg.idx_dim as u64);
        mix(cfg.idx_block as u64);
        mix(cfg.idx_heads as u64);
        mix(cfg.n_expert as u64);
        mix(cfg.n_expert_used as u64);
        mix(cfg.moe_intermediate_size as u64);
        mix(cfg.ssm_state as u64);
        mix(cfg.ssm_v_heads as u64);
        mix(cfg.ssm_k_heads as u64);
        mix(cfg.ssm_d_conv as u64);
        mix(cfg.ssm_conv_channels as u64);
        mix(cfg.ple_conv_kernel as u64);
        mix(cfg.ple_dilation as u64);
        mix(cfg.ple_layer.map(|v| v as u64 + 1).unwrap_or(0));
        mix(cfg.hc as u64);
        mix(cfg.vocab_size as u64);
        mix(cfg.rms_eps.to_bits() as u64);
        mix(self.kv_quant as u64);
        mix(self.qsa_max_ctx as u64);
        mix(self.prefill_batch as u64);
        h
    }

    /// Snapshot the session's full state (after prefill or any decode step) to
    /// `path`. `logits` are the last-next-token logits for `pos` (saved so a
    /// restored session can sample immediately without a forward pass).
    pub fn save_session(&self, s: &Session, logits: &[f32], path: &Path) -> Result<HydrationStats, String> {
        if self.mtp.is_some() || self.dflash.is_some() {
            return Err("hydration: MTP/DFlash sessions are not supported".into());
        }
        if self.host_kv {
            return Err("hydration: host KV tier sessions are not supported".into());
        }
        let t0 = std::time::Instant::now();
        let cfg = &self.model.cfg;
        let pos = s.pos;
        if pos == 0 {
            return Err("hydration: empty session".into());
        }
        if pos > self.qsa_max_ctx {
            return Err("hydration: pos exceeds qsa_max_ctx".into());
        }
        let hc_dim = cfg.hc * cfg.hidden_size;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let idim = cfg.idx_dim;
        let rblk = cfg.idx_block.max(1);
        let kv_cap = self.qsa_kv_ctx.get().max(pos);

        // ---- host metadata
        let mut meta = Vec::new();
        put_u64(&mut meta, self.hyd_fp());
        put_u32(&mut meta, self.kv_quant as u32);
        put_u32(&mut meta, pos as u32);
        put_u32(&mut meta, self.qsa_kv_ctx.get() as u32);
        put_u32(&mut meta, s.ple_head as u32);
        put_i32(&mut meta, s.last_token.unwrap_or(-1));
        put_u64(&mut meta, self.state_tag);
        put_f32s(&mut meta, &s.last_r);
        put_u32(&mut meta, s.tokens.len() as u32);
        for &t in &s.tokens {
            put_i32(&mut meta, t);
        }
        put_f32s(&mut meta, logits);
        // Expert-cache state: mapping + policy counters so a hydrated session
        // sees the same residents as the prefill that produced the snapshot
        // (the expert path is cache-placement sensitive; identical mapping is
        // required for bit-identical greedy output).
        put_u32(&mut meta, self.cache_slots.get() as u32);
        put_u32(&mut meta, self.cache_pool_start as u32);
        put_u32(&mut meta, self.cache_pool_end.get() as u32);
        put_u64(&mut meta, self.token_count.get());
        put_u64(&mut meta, self.cache_hits.get());
        put_u64(&mut meta, self.cache_misses.get());
        {
            let sk = self.cache_slot_key.borrow();
            put_u32(&mut meta, sk.len() as u32);
            for k in sk.iter() {
                put_u32(&mut meta, k.unwrap_or(u32::MAX));
            }
            let fq = self.cache_freq.borrow();
            put_u32(&mut meta, fq.len() as u32);
            for &f in fq.iter() {
                put_u32(&mut meta, f);
            }
            let rf = self.cache_ref.borrow();
            put_u32(&mut meta, rf.len() as u32);
            for &b in rf.iter() {
                meta.push(if b { 1 } else { 0 });
            }
            let pv = self.cache_prev.borrow();
            put_u32(&mut meta, pv.len() as u32);
            for &v in pv.iter() {
                put_u32(&mut meta, v);
            }
            let nx = self.cache_next.borrow();
            put_u32(&mut meta, nx.len() as u32);
            for &v in nx.iter() {
                put_u32(&mut meta, v);
            }
            let fr = self.cache_free.borrow();
            put_u32(&mut meta, fr.len() as u32);
            for &v in fr.iter() {
                put_u32(&mut meta, v);
            }
        }
        put_u32(&mut meta, self.cache_head.get());
        put_u32(&mut meta, self.cache_tail.get());
        put_u32(&mut meta, self.cache_hand.get() as u32);
        {
            let heat = self.heat.borrow();
            put_u32(&mut meta, heat.len() as u32);
            for row in heat.iter() {
                put_u32(&mut meta, row.len() as u32);
                for &v in row.iter() {
                    meta.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        // ---- device blobs (collect sizes; metadata records lengths)
        struct Blob {
            ptr: u64,
            len: usize,
        }
        let mut blobs: Vec<Blob> = Vec::new();
        let ple_bytes = if self.ple.is_some() {
            ((cfg.ple_conv_kernel.max(1) - 1) * cfg.ple_dilation * hc_dim) * 4
        } else {
            0
        };
        if ple_bytes > 0 {
            blobs.push(Blob { ptr: self.ws.ple_ring, len: ple_bytes });
        }
        let gdn_layers = self.layers.iter().filter(|l| l.gdn.is_some()).count();
        let qsa_layers = self.qsa_devs.borrow().iter().filter(|d| d.is_some()).count();
        let conv_len = (cfg.ssm_d_conv - 1) * cfg.ssm_conv_channels;
        let st_len = cfg.ssm_v_heads * cfg.ssm_state * cfg.ssm_state;
        for lw in &self.layers {
            if let Some(gd) = lw.gdn {
                blobs.push(Blob { ptr: gd.conv_state, len: conv_len * 4 });
                blobs.push(Blob { ptr: gd.state, len: st_len * 4 });
            }
        }
        let qsa_devs = self.qsa_devs.borrow();
        if qsa_layers > 0 {
            for l in 0..qsa_devs.len() {
                let qd = match qsa_devs.get(l).and_then(|d| *d) {
                    Some(q) => q,
                    None => continue,
                };
                let nb = pos / rblk;
                match self.kv_quant {
                    0 => {
                        blobs.push(Blob { ptr: qd.k_cache, len: pos * nkv * hd * 4 });
                        blobs.push(Blob { ptr: qd.v_cache, len: pos * nkv * hd * 4 });
                    }
                    1 => {
                        let cb = nkv * hd;
                        let sb = nkv * (hd / 64) * 2;
                        blobs.push(Blob { ptr: qd.k_q, len: pos * cb });
                        blobs.push(Blob { ptr: qd.k_s, len: pos * sb });
                        blobs.push(Blob { ptr: qd.v_q, len: pos * cb });
                        blobs.push(Blob { ptr: qd.v_s, len: pos * sb });
                    }
                    2 => {
                        let cb = nkv * hd;
                        let sb = nkv * (hd / 64) * 2;
                        let vq = nkv * (hd / 32) * 18;
                        blobs.push(Blob { ptr: qd.k_q, len: pos * cb });
                        blobs.push(Blob { ptr: qd.k_s, len: pos * sb });
                        blobs.push(Blob { ptr: qd.v_q, len: pos * vq });
                        blobs.push(Blob { ptr: qd.v_s, len: pos * sb });
                    }
                    _ => {
                        let cb = nkv * (hd / 2);
                        let ks = nkv * (hd / 64) * 2;
                        let vs = nkv * (hd / 32) * 2;
                        blobs.push(Blob { ptr: qd.k_q, len: pos * cb });
                        blobs.push(Blob { ptr: qd.k_s, len: pos * ks });
                        blobs.push(Blob { ptr: qd.v_q, len: pos * cb });
                        blobs.push(Blob { ptr: qd.v_s, len: pos * vs });
                    }
                }
                blobs.push(Blob { ptr: qd.raw_cache, len: pos * idim * 2 });
                blobs.push(Blob { ptr: qd.pooled, len: nb * idim * 2 });
                blobs.push(Blob { ptr: qd.dead, len: idim * 4 });
            }
        }
        drop(qsa_devs);
        let total_dev: usize = blobs.iter().map(|b| b.len).sum();
        let payload_len = meta.len() + total_dev;
        let mut header = Vec::with_capacity(HEADER_BYTES);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(&(payload_len as u64).to_le_bytes());
        header.extend_from_slice(&(pos as u64).to_le_bytes()); // checksum placeholder
        // header[40..] reserved
        header.resize(HEADER_BYTES, 0);

        // ---- copy device blobs into one pinned staging buffer
        let be = &self.be;
        be.sync_inner().map_err(|e| format!("hydrate sync: {e}"))?;
        let pinned = be
            .alloc_host_pinned(payload_len.max(16))
            .map_err(|e| format!("hydrate pinned {payload_len} B: {e}"))?;
        let base = pinned as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(meta.as_ptr(), base, meta.len());
        }
        let mut off = meta.len();
        let mut copy_err: Option<String> = None;
        for b in &blobs {
            if b.len == 0 {
                continue;
            }
            if let Err(e) = be.copy_d2h_async(unsafe { base.add(off) }, b.ptr, b.len) {
                copy_err = Some(format!("hydrate d2h: {e}"));
                break;
            }
            off += b.len;
        }
        let sync_res = be.sync_inner();
        if let Some(e) = copy_err {
            let _ = be.free(pinned);
            return Err(e);
        }
        if let Err(e) = sync_res {
            let _ = be.free(pinned);
            return Err(format!("hydrate d2h sync: {e}"));
        }
        let payload: &[u8] = unsafe { std::slice::from_raw_parts(base, payload_len) };
        let checksum = fnv1a(payload);
        let fp = self.hyd_fp();
        header[32..40].copy_from_slice(&checksum.to_le_bytes());
        header[40..48].copy_from_slice(&fp.to_le_bytes());
        header[48..52].copy_from_slice(&(pos as u32).to_le_bytes());
        header[52..56].copy_from_slice(&(self.kv_quant as u32).to_le_bytes());
        header[56..60].copy_from_slice(&(kv_cap as u32).to_le_bytes());

        // ---- atomic write: tmp file + fsync + rename
        let tmp = path.with_file_name(format!(
            "{}.tmp-{}",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("session"),
            std::process::id()
        ));
        let wr = (|| -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&header)?;
            f.write_all(payload)?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, path)?;
            Ok(())
        })();
        let _ = be.free(pinned);
        if let Err(e) = wr {
            let _ = fs::remove_file(&tmp);
            return Err(format!("hydrate write {}: {e}", path.display()));
        }
        Ok(HydrationStats {
            bytes: (HEADER_BYTES + payload_len) as u64,
            tokens: pos,
            layers: gdn_layers + qsa_layers,
            io_ms: t0.elapsed().as_secs_f64() * 1e3,
            kv_cap,
        })
    }

    /// Restore a snapshot written by `save_session` into `s`, returning the
    /// saved last-prefill logits. Any mismatch (fingerprint, layout, checksum,
    /// truncation) returns Err; the caller should then run a full prefill.
    pub fn load_session(&self, s: &mut Session, path: &Path) -> Result<(Vec<f32>, HydrationStats), String> {
        if self.mtp.is_some() || self.dflash.is_some() {
            return Err("hydration: MTP/DFlash sessions are not supported".into());
        }
        if self.host_kv {
            return Err("hydration: host KV tier sessions are not supported".into());
        }
        let t0 = std::time::Instant::now();
        let cfg = &self.model.cfg;
        let data = fs::read(path).map_err(|e| format!("hydration read {}: {e}", path.display()))?;
        let t_read = t0.elapsed().as_secs_f64() * 1e3;
        if data.len() < HEADER_BYTES || &data[..8] != &MAGIC[..] {
            return Err("hydration: bad magic".into());
        }
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(format!("hydration: unsupported version {version}"));
        }
        let payload_len = u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize;
        if HEADER_BYTES + payload_len != data.len() {
            return Err("hydration: payload length mismatch".into());
        }
        let checksum = u64::from_le_bytes(data[32..40].try_into().unwrap());
        let fp = u64::from_le_bytes(data[40..48].try_into().unwrap());
        if fp != self.hyd_fp() {
            return Err("hydration: model/config fingerprint mismatch".into());
        }
        let payload = &data[HEADER_BYTES..];
        if fnv1a(payload) != checksum {
            return Err("hydration: checksum mismatch".into());
        }
        let t_hash = t0.elapsed().as_secs_f64() * 1e3;
        let mut r = Reader { b: payload, o: 0 };
        let meta_fp = r.u64()?;
        if meta_fp != fp {
            return Err("hydration: meta fingerprint mismatch".into());
        }
        let kv_quant = r.u32()? as u8;
        if kv_quant != self.kv_quant {
            return Err("hydration: kv_quant mismatch".into());
        }
        let pos = r.u32()? as usize;
        let saved_cap = r.u32()? as usize;
        let ple_head = r.u32()? as usize;
        let last_token = r.i32()?;
        let _state_tag = r.u64()?;
        let last_r = r.f32s()?;
        let ntok = r.u32()? as usize;
        let mut tokens = Vec::with_capacity(ntok);
        for _ in 0..ntok {
            tokens.push(r.i32()?);
        }
        let logits = r.f32s()?;
        let saved_cache_slots = r.u32()? as usize;
        let saved_pool_start = r.u32()? as usize;
        let saved_pool_end = r.u32()? as usize;
        let saved_token_count = r.u64()?;
        let saved_hits = r.u64()?;
        let saved_misses = r.u64()?;
        let nsk = r.u32()? as usize;
        if nsk != self.cache_slots.get() {
            // A snapshot taken after post-prefill cache growth carries extra
            // pool slots: grow the same number of slots now (they are rebuilt
            // from mmap below). Shrinking is not supported -> fallback prefill.
            let cur = self.cache_slots.get();
            if nsk < cur || !self.cache_lfu {
                return Err("hydration: cache slot count mismatch".into());
            }
            let diff = nsk - cur;
            if diff % CACHE_POOL_CHUNK != 0 {
                return Err("hydration: cache slot growth not chunk aligned".into());
            }
            let added = self
                .grow_cache_pool_chunks(diff)
                .map_err(|e| format!("hydration cache grow: {e}"))?;
            if added != diff {
                return Err(format!(
                    "hydration: cache grow short ({added} of {diff} slots)"
                ));
            }
        }
        let mut saved_slot_key: Vec<Option<u32>> = Vec::with_capacity(nsk);
        for _ in 0..nsk {
            let v = r.u32()?;
            saved_slot_key.push(if v == u32::MAX { None } else { Some(v) });
        }
        let nfq = r.u32()? as usize;
        let mut saved_freq = Vec::with_capacity(nfq);
        for _ in 0..nfq {
            saved_freq.push(r.u32()?);
        }
        let nrf = r.u32()? as usize;
        let saved_ref_bytes = r.bytes(nrf)?.to_vec();
        let npv = r.u32()? as usize;
        let mut saved_prev = Vec::with_capacity(npv);
        for _ in 0..npv {
            saved_prev.push(r.u32()?);
        }
        let nnx = r.u32()? as usize;
        let mut saved_next = Vec::with_capacity(nnx);
        for _ in 0..nnx {
            saved_next.push(r.u32()?);
        }
        let nfr = r.u32()? as usize;
        let mut saved_free = Vec::with_capacity(nfr);
        for _ in 0..nfr {
            saved_free.push(r.u32()?);
        }
        let saved_head = r.u32()?;
        let saved_tail = r.u32()?;
        let saved_hand = r.u32()? as usize;
        let nh = r.u32()? as usize;
        let mut saved_heat: Vec<Vec<u16>> = Vec::with_capacity(nh);
        for _ in 0..nh {
            let m = r.u32()? as usize;
            let bytes = r.bytes(m * 2)?;
            let mut row = Vec::with_capacity(m);
            for c in bytes.chunks_exact(2) {
                row.push(u16::from_le_bytes(c.try_into().unwrap()));
            }
            saved_heat.push(row);
        }
        let hc_dim = cfg.hc * cfg.hidden_size;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let idim = cfg.idx_dim;
        let rblk = cfg.idx_block.max(1);
        if pos == 0 || pos > self.qsa_max_ctx {
            return Err("hydration: invalid token count".into());
        }
        if ntok < pos {
            return Err("hydration: token list shorter than pos".into());
        }
        let _ = saved_cap;

        // expected device blob sizes (must mirror save_session)
        let ple_bytes = if self.ple.is_some() {
            ((cfg.ple_conv_kernel.max(1) - 1) * cfg.ple_dilation * hc_dim) * 4
        } else {
            0
        };
        let conv_len = (cfg.ssm_d_conv - 1) * cfg.ssm_conv_channels;
        let st_len = cfg.ssm_v_heads * cfg.ssm_state * cfg.ssm_state;
        let gdn_layers = self.layers.iter().filter(|l| l.gdn.is_some()).count();
        let qsa_layers = self.qsa_devs.borrow().iter().filter(|d| d.is_some()).count();
        let nb = pos / rblk;
        let qsa_per_layer: usize = match self.kv_quant {
            0 => 2 * pos * nkv * hd * 4,
            1 => 2 * pos * nkv * hd + 2 * pos * nkv * (hd / 64) * 2,
            2 => pos * nkv * hd + pos * nkv * (hd / 64) * 2 + pos * nkv * (hd / 32) * 18 + pos * nkv * (hd / 64) * 2,
            _ => 2 * pos * nkv * (hd / 2) + pos * nkv * (hd / 64) * 2 + pos * nkv * (hd / 32) * 2,
        } + pos * idim * 2
            + nb * idim * 2
            + idim * 4;
        let meta_end = r.o;
        let expect_total = meta_end + ple_bytes + gdn_layers * (conv_len + st_len) * 4 + qsa_layers * qsa_per_layer;
        if expect_total != payload.len() {
            return Err(format!(
                "hydration: state size mismatch (file {} B, expected {} B)",
                payload.len(),
                expect_total
            ));
        }

        // grow KV capacity to cover the restored sequence
        self.ensure_qsa_kv_capacity(pos)?;
        let t_kv = t0.elapsed().as_secs_f64() * 1e3;

        let be = &self.be;
        be.sync_inner().map_err(|e| format!("hydration sync: {e}"))?;
        let dev_payload = &payload[meta_end..];
        let pinned = be
            .alloc_host_pinned(dev_payload.len().max(16))
            .map_err(|e| format!("hydration pinned: {e}"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(dev_payload.as_ptr(), pinned as *mut u8, dev_payload.len());
        }
        let base = pinned as u64;
        let mut off = 0usize;
        let mut err: Option<String> = None;
        let mut h2d = |ptr: u64, len: usize| -> Result<(), String> {
            if len == 0 {
                return Ok(());
            }
            be.copy_h2d_async(ptr, (base + off as u64) as *const u8, len)
                .map_err(|e| format!("hydration h2d: {e}"))?;
            off += len;
            Ok(())
        };
        if ple_bytes > 0 {
            if let Err(e) = h2d(self.ws.ple_ring, ple_bytes) {
                err = Some(e);
            }
        }
        if err.is_none() {
            for lw in &self.layers {
                if let Some(gd) = lw.gdn {
                    for (ptr, len) in [(gd.conv_state, conv_len * 4), (gd.state, st_len * 4)] {
                        if let Err(e) = h2d(ptr, len) {
                            err = Some(e);
                            break;
                        }
                    }
                    if err.is_some() {
                        break;
                    }
                }
            }
        }
        if err.is_none() {
            let qsa_devs = self.qsa_devs.borrow();
            for l in 0..qsa_devs.len() {
                let qd = match qsa_devs.get(l).and_then(|d| *d) {
                    Some(q) => q,
                    None => continue,
                };
                let parts: Vec<(u64, usize)> = match self.kv_quant {
                    0 => vec![
                        (qd.k_cache, pos * nkv * hd * 4),
                        (qd.v_cache, pos * nkv * hd * 4),
                    ],
                    1 => vec![
                        (qd.k_q, pos * nkv * hd),
                        (qd.k_s, pos * nkv * (hd / 64) * 2),
                        (qd.v_q, pos * nkv * hd),
                        (qd.v_s, pos * nkv * (hd / 64) * 2),
                    ],
                    2 => vec![
                        (qd.k_q, pos * nkv * hd),
                        (qd.k_s, pos * nkv * (hd / 64) * 2),
                        (qd.v_q, pos * nkv * (hd / 32) * 18),
                        (qd.v_s, pos * nkv * (hd / 64) * 2),
                    ],
                    _ => vec![
                        (qd.k_q, pos * nkv * (hd / 2)),
                        (qd.k_s, pos * nkv * (hd / 64) * 2),
                        (qd.v_q, pos * nkv * (hd / 2)),
                        (qd.v_s, pos * nkv * (hd / 32) * 2),
                    ],
                };
                for (ptr, len) in parts {
                    if let Err(e) = h2d(ptr, len) {
                        err = Some(e);
                        break;
                    }
                }
                if err.is_none() {
                    for (ptr, len) in [
                        (qd.raw_cache, pos * idim * 2),
                        (qd.pooled, nb * idim * 2),
                        (qd.dead, idim * 4),
                    ] {
                        if let Err(e) = h2d(ptr, len) {
                            err = Some(e);
                            break;
                        }
                    }
                }
                if err.is_some() {
                    break;
                }
            }
        }
        let sync = be.sync_inner();
        let _ = be.free(pinned);
        if let Some(e) = err {
            return Err(e);
        }
        sync.map_err(|e| format!("hydration h2d sync: {e}"))?;
        let t_state = t0.elapsed().as_secs_f64() * 1e3;

        // ---- restore expert cache mapping/policy and rebuild differing slots
        // from the mmap'd expert weights (contents are read-only model data,
        // so only the slot mapping needs to travel in the snapshot).
        let n_layer = cfg.n_layer;
        let n_exp = cfg.n_expert;
        // The snapshot may have been taken after post-prefill cache growth
        // (pool_end > prefill pool_end): grow back the pool chunks it had so
        // the restored mapping's slots exist again.
        let cur_pool_end = self.cache_pool_end.get();
        if saved_pool_end > cur_pool_end {
            let diff = saved_pool_end - cur_pool_end;
            if diff % CACHE_POOL_CHUNK != 0 {
                return Err("hydration: cache pool growth not chunk aligned".into());
            }
            let added = self
                .grow_cache_pool_chunks(diff)
                .map_err(|e| format!("hydration cache pool grow: {e}"))?;
            if added != diff {
                return Err("hydration: cache pool grow short".into());
            }
        }
        if saved_pool_start != self.cache_pool_start
            || saved_pool_end < self.cache_pool_start
            || saved_pool_end > self.cache_pool_end.get()
        {
            return Err("hydration: cache pool layout mismatch".into());
        }
        for (slot, k) in saved_slot_key.iter().enumerate() {
            if let Some(key) = *k {
                if (key >> 8) as usize >= n_layer || (key & 0xff) as usize >= n_exp {
                    return Err("hydration: invalid cached expert key".into());
                }
                if slot >= self.cache_pool_start && slot >= saved_pool_end {
                    return Err("hydration: cached expert in released pool slot".into());
                }
            }
        }
        let cur_end = self.cache_pool_end.get();
        if cur_end > saved_pool_end {
            let excess = (cur_end - saved_pool_end) * self.slot_bytes;
            self.release_cache_pool_bytes(excess)?;
        }
        let nslots = self.cache_slots.get();
        if saved_ref_bytes.len() != nslots
            || saved_freq.len() != self.cache_freq.borrow().len()
            || saved_prev.len() != nslots
            || saved_next.len() != nslots
            || saved_heat.len() != self.heat.borrow().len()
        {
            return Err("hydration: cache policy state size mismatch".into());
        }
        let sb = self.slot_bytes;
        let todo: Vec<(usize, u32)> = {
            let cur_sk = self.cache_slot_key.borrow();
            saved_slot_key
                .iter()
                .enumerate()
                .filter_map(|(slot, k)| match (*k, cur_sk.get(slot).copied().flatten()) {
                    (Some(key), cur) if cur != Some(key) => Some((slot, key)),
                    _ => None,
                })
                .collect()
        };
        let mut rebuilt = 0usize;
        if !todo.is_empty() {
            self.be.sync_inner().map_err(|e| format!("hydration cache sync: {e}"))?;
            let pin0 = self.pinned_exp;
            let pin_bytes = self._pinned_exp_bytes;
            let pin1 = self.be.alloc_host_pinned(pin_bytes).unwrap_or(0);
            let cap_slots = (pin_bytes / sb).max(1);
            let chunks: Vec<&[(usize, u32)]> = todo.chunks(cap_slots).collect();
            let infos = &self.expert_info;
            let fill = |pin: u64, chunk: &[(usize, u32)]| {
                use rayon::prelude::*;
                let mut tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(chunk.len() * 3);
                for (j, &(_, key)) in chunk.iter().enumerate() {
                    let layer = (key >> 8) as usize;
                    let e = (key & 0xff) as usize;
                    let info = &infos[layer];
                    let pin_off = (pin + (j * sb) as u64) as usize;
                    tasks.push((info.gate_addr + e * info.gate_bytes, pin_off, info.gate_bytes));
                    tasks.push((
                        info.up_addr + e * info.up_bytes,
                        pin_off + info.gate_bytes,
                        info.up_bytes,
                    ));
                    tasks.push((
                        info.down_addr + e * info.down_bytes,
                        pin_off + info.gate_bytes + info.up_bytes,
                        info.down_bytes,
                    ));
                }
                tasks.par_iter().for_each(|&(sp, dp, n)| unsafe {
                    std::ptr::copy_nonoverlapping(sp as *const u8, dp as *mut u8, n);
                });
            };
            let issue = |pin: u64, chunk: &[(usize, u32)]| -> Result<usize, String> {
                for (j, &(slot, key)) in chunk.iter().enumerate() {
                    let layer = (key >> 8) as usize;
                    let info = &self.expert_info[layer];
                    let pin_off = pin + (j * sb) as u64;
                    let dst = self.slot_addr(slot);
                    self.be
                        .copy_h2d_async(dst, pin_off as *const u8, info.gate_bytes)
                        .map_err(|e| format!("hydration cache copy gate: {e}"))?;
                    self.be
                        .copy_h2d_async(
                            dst + info.gate_bytes as u64,
                            (pin_off + info.gate_bytes as u64) as *const u8,
                            info.up_bytes,
                        )
                        .map_err(|e| format!("hydration cache copy up: {e}"))?;
                    self.be
                        .copy_h2d_async(
                            dst + (info.gate_bytes + info.up_bytes) as u64,
                            (pin_off + (info.gate_bytes + info.up_bytes) as u64) as *const u8,
                            info.down_bytes,
                        )
                        .map_err(|e| format!("hydration cache copy down: {e}"))?;
                }
                Ok(chunk.len())
            };
            if pin1 == 0 {
                for chunk in chunks.iter() {
                    fill(pin0, chunk);
                    self.be
                        .sync_inner()
                        .map_err(|e| format!("hydration cache copy sync: {e}"))?;
                    rebuilt += issue(pin0, chunk)?;
                    self.be
                        .sync_inner()
                        .map_err(|e| format!("hydration cache copy sync: {e}"))?;
                }
            } else {
                // Double-buffered: host copy of batch i+1 (rayon parallel over
                // slots) overlaps the DMA of batch i.
                fill(pin0, chunks[0]);
                self.be
                    .sync_inner()
                    .map_err(|e| format!("hydration cache copy sync: {e}"))?;
                for (ci, chunk) in chunks.iter().enumerate() {
                    let cur = if ci % 2 == 0 { pin0 } else { pin1 };
                    let nxt = if ci % 2 == 0 { pin1 } else { pin0 };
                    rebuilt += issue(cur, chunk)?;
                    if ci + 1 < chunks.len() {
                        fill(nxt, chunks[ci + 1]);
                    }
                    self.be
                        .sync_inner()
                        .map_err(|e| format!("hydration cache copy sync: {e}"))?;
                }
                let _ = self.be.free(pin1);
            }
        }
        {
            let mut map = self.cache_map.borrow_mut();
            map.clear();
            for (slot, k) in saved_slot_key.iter().enumerate() {
                if let Some(key) = *k {
                    map.insert(key, slot);
                }
            }
            *self.cache_slot_key.borrow_mut() = saved_slot_key;
            *self.cache_ref.borrow_mut() = saved_ref_bytes.iter().map(|&b| b != 0).collect();
            *self.cache_inflight.borrow_mut() = vec![false; self.cache_slots.get()];
            *self.cache_freq.borrow_mut() = saved_freq;
            *self.cache_prev.borrow_mut() = saved_prev;
            *self.cache_next.borrow_mut() = saved_next;
            *self.cache_free.borrow_mut() = saved_free;
            self.cache_head.set(saved_head);
            self.cache_tail.set(saved_tail);
            self.cache_hand.set(saved_hand);
            *self.heat.borrow_mut() = saved_heat;
            self.token_count.set(saved_token_count);
            self.cache_hits.set(saved_hits);
            self.cache_misses.set(saved_misses);
        }
        if rebuilt > 0 || std::env::var_os("HAOMANA_HYD_PROF").is_some() {
            eprintln!(
                "[hydrate] expert cache restored: {rebuilt} slots rebuilt from mmap ({:.1} MiB), pool_end {}",
                rebuilt as f64 * sb as f64 / 1048576.0,
                self.cache_pool_end.get()
            );
        }
        if std::env::var_os("HAOMANA_HYD_PROF").is_some() {
            let t_cache = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[hydrate-prof] read={:.0}ms hash={:.0}ms kv_grow={:.0}ms state_copy={:.0}ms cache={:.0}ms total={:.0}ms",
                t_read, t_hash - t_read, t_kv - t_hash, t_state - t_kv, t_cache - t_state, t_cache
            );
        }

        // ---- restore host session
        s.pos = pos;
        s.tokens = tokens;
        s.last_token = if last_token < 0 { None } else { Some(last_token) };
        s.ple_head = ple_head;
        s.last_r = last_r;
        s.gpu_tag = self.state_tag;
        // host mirrors of recurrent state are not used by the GPU path
        for g in s.gdn.iter_mut() {
            g.conv.iter_mut().for_each(|v| *v = 0.0);
            g.state.iter_mut().for_each(|v| *v = 0.0);
        }
        for q in s.qsa.iter_mut() {
            q.k.clear();
            q.v.clear();
            q.raw.clear();
        }
        if !s.ple_ring.is_empty() {
            s.ple_ring.iter_mut().for_each(|v| *v = 0.0);
        }
        // derived bf16 K/V copies are stale: repack lazily on next sparse prefill
        {
            let mut upto = self.qsa_kv16_upto.borrow_mut();
            for v in upto.iter_mut() {
                *v = 0;
            }
        }
        Ok((
            logits,
            HydrationStats {
                bytes: data.len() as u64,
                tokens: pos,
                layers: gdn_layers + qsa_layers,
                io_ms: t0.elapsed().as_secs_f64() * 1e3,
                kv_cap: self.qsa_kv_ctx.get(),
            },
        ))
    }
}
