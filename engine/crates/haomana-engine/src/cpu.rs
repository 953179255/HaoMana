//! CPU reference forward of Qwen4-Exp (qwen4-35b-a3b).
//!
//! Everything is evaluated in f32 over mmap'd GGUF weights, with activations
//! rounded to bf16 at the same boundaries the device engine uses. This is the
//! oracle for the Level Zero kernels and a working (slow) backend on its own.

use crate::weight::{dot, round_bf16, round_bf16_inplace, sigmoid, silu, softplus, Weight};
use crate::ModelConfig;
use haomana_gguf::tokenizer::Tokenizer;
use haomana_gguf::Gguf;
use std::path::Path;

pub struct Model {
    pub g: Gguf,
    pub ple_table: Option<Gguf>,
    pub cfg: ModelConfig,
    pub tok: Tokenizer,
}

impl Model {
    /// `ple_path`: the second GGUF shard holding `per_layer_token_embd.weight`
    /// (the 10.7 GiB n-gram table). Without it the PLE block is skipped.
    pub fn load(trunk: impl AsRef<Path>, ple_path: Option<impl AsRef<Path>>) -> Result<Self, String> {
        let g = Gguf::open(trunk.as_ref()).map_err(|e| format!("open trunk: {e}"))?;
        let mut cfg = ModelConfig::from_gguf(&g).map_err(|e| format!("config: {e}"))?;
        if let Ok(v) = std::env::var("HAOMANA_IDX_TOPK") {
            if let Ok(k) = v.trim().parse::<usize>() {
                cfg.idx_top_k = k;
            }
        }
        let tok = Tokenizer::from_gguf(&g).map_err(|e| format!("tokenizer: {e}"))?;
        let ple_table = match ple_path {
            Some(p) => Some(Gguf::open(p.as_ref()).map_err(|e| format!("open ple: {e}"))?),
            None => None,
        };
        Ok(Model { g, ple_table, cfg, tok })
    }

    fn w(&self, name: &str) -> Result<Weight<'_>, String> {
        Weight::new(&self.g, name)
    }

    fn wl(&self, layer: usize, suffix: &str) -> Result<Weight<'_>, String> {
        self.w(&format!("blk.{layer}.{suffix}"))
    }

    // ------------------------------------------------------------------ GR

    /// Gated-residual (hyper-connection) read: collapses `R` (hc, n_embd) into
    /// `mixed` (bf16-rounded) and returns the per-stream inject values.
    fn gr_read(&self, prefix: &str, r: &[f32], with_inject: bool) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cfg = &self.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let lr = cfg.hc_lr;
        let hc_dim = hc * n;
        let w_norm = self.w(&format!("{prefix}norm.weight"))?.dequant_all()?;
        let w_down = self.w(&format!("{prefix}down.weight"))?;
        let w_up = self.w(&format!("{prefix}up.weight"))?;
        let w_inject = if with_inject {
            Some(self.w(&format!("{prefix}inject.weight"))?)
        } else {
            None
        };

        // per-stream RMSNorm -> xn (unrounded) and xq (bf16)
        let mut xn = vec![0f32; hc_dim];
        for c in 0..hc {
            let row = &r[c * n..(c + 1) * n];
            let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = (1.0 / (ss / n as f64 + cfg.rms_eps as f64).sqrt()) as f32;
            for d in 0..n {
                xn[c * n + d] = row[d] * inv * w_norm[c * n + d];
            }
        }
        let mut xq = xn.clone();
        round_bf16_inplace(&mut xq);

        // lo = silu((xq @ w_down^T) / hc)
        let lo_pre = w_down.gemv_vec(&xq)?;
        let mut lo: Vec<f32> = lo_pre.iter().map(|&v| round_bf16(silu(v / hc as f32))).collect();
        if lo.len() < lr {
            return Err(format!("gr_read: w_down produced {} < hc_lr {lr}", lo.len()));
        }
        lo.truncate(lr);

        // gate = sigmoid(lq @ w_up^T), mixed = mean_c xn * gate
        let gate = w_up.gemv_vec(&lo)?;
        if gate.len() != hc_dim {
            return Err(format!("gr_read: w_up produced {} != hc_dim {hc_dim}", gate.len()));
        }
        let mut mixed = vec![0f32; n];
        for c in 0..hc {
            for d in 0..n {
                mixed[d] += xn[c * n + d] * sigmoid(gate[c * n + d]);
            }
        }
        for v in mixed.iter_mut() {
            *v = round_bf16(*v / hc as f32);
        }

        let inject = if let Some(wi) = w_inject {
            let mut inj = wi.gemv_vec(&xq)?;
            for v in inj.iter_mut() {
                *v = round_bf16(*v);
            }
            inj
        } else {
            vec![0f32; hc]
        };
        Ok((mixed, inject))
    }

    // ------------------------------------------------------------------ PLE

    fn ple_update(&self, s: &mut Session, r: &mut [f32], pos: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let hc_dim = hc * n;
        let table = self
            .ple_table
            .as_ref()
            .ok_or_else(|| "PLE layer present but no PLE table shard loaded".to_string())?;
        let n_heads = cfg.ple_heads_per_ngram * (cfg.ple_ngram - 1);
        let head_dim = cfg.ple_head_dim;
        if n_heads * head_dim != n {
            return Err(format!("PLE: {n_heads} heads x {head_dim} != n_embd {n}"));
        }
        // 1. n-gram row ids from the token history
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
        // 2. gather PLE rows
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
        // 3. projections + grouped norms
        let key_w = self.wl(cfg.ple_layer.unwrap(), "ple_key.weight")?;
        let value_w = self.wl(cfg.ple_layer.unwrap(), "ple_value.weight")?;
        let norm_key = self.wl(cfg.ple_layer.unwrap(), "ple_norm_key.weight")?.dequant_all()?;
        let norm_query = self.wl(cfg.ple_layer.unwrap(), "ple_norm_query.weight")?.dequant_all()?;
        let norm_conv = self.wl(cfg.ple_layer.unwrap(), "ple_norm_conv.weight")?.dequant_all()?;
        let conv_w = self.wl(cfg.ple_layer.unwrap(), "ple_conv1d.weight")?.dequant_all()?;

        let key = key_w.gemv_vec(&emb)?;
        let value = value_w.gemv_vec(&emb)?;
        if key.len() != hc_dim || value.len() != n {
            return Err(format!(
                "PLE: key {} (want {hc_dim}), value {} (want {n})",
                key.len(),
                value.len()
            ));
        }
        let mut key_n = grouped_norm(&key, &norm_key, hc, n, cfg.rms_eps);
        let mut query_n = grouped_norm(r, &norm_query, hc, n, cfg.rms_eps);
        round_bf16_inplace(&mut key_n);
        round_bf16_inplace(&mut query_n);
        let mut value_r = value;
        round_bf16_inplace(&mut value_r);

        // 4. gate-value: s = dot(key, query)/sqrt(n); gate = sigmoid(sign(s)*sqrt(max(|s|,1e-6)))
        let inv_sqrt = 1.0f32 / (n as f32).sqrt();
        let mut gated = vec![0f32; hc_dim];
        for c in 0..hc {
            let raw = dot(&key_n[c * n..(c + 1) * n], &query_n[c * n..(c + 1) * n]) * inv_sqrt;
            let sign = if raw >= 0.0 { 1.0 } else { -1.0 };
            let g = sign * raw.abs().max(1e-6).sqrt();
            let gate = sigmoid(g);
            for d in 0..n {
                gated[c * n + d] = round_bf16(value_r[d] * gate);
            }
        }
        let mut normalized = grouped_norm(&gated, &norm_conv, hc, n, cfg.rms_eps);
        round_bf16_inplace(&mut normalized);

        // 5. dilated conv over the last 9 tokens (taps t-9, t-6, t-3, t) + SiLU + residual
        let sl = GroupedRmsRenormGuard;
        let _ = sl;
        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_dilation; // 9
        let head = s.ple_head;
        let r0 = head;
        let r1 = (head + cfg.ple_dilation) % state_len;
        let r2 = (head + 2 * cfg.ple_dilation) % state_len;
        let ring = &s.ple_ring;
        for c in 0..hc_dim {
            let w = &conv_w[c * cfg.ple_conv_kernel..(c + 1) * cfg.ple_conv_kernel];
            let conv_val = ring[r0 * hc_dim + c] * w[0]
                + ring[r1 * hc_dim + c] * w[1]
                + ring[r2 * hc_dim + c] * w[2]
                + normalized[c] * w[3];
            let elem = round_bf16(gated[c] + silu(conv_val));
            r[c] = round_bf16(r[c] + elem);
        }
        for c in 0..hc_dim {
            s.ple_ring[head * hc_dim + c] = normalized[c];
        }
        s.ple_head = (head + 1) % state_len;
        Ok(())
    }

    // ------------------------------------------------------------------ GDN

    fn gdn_layer(&self, layer: usize, st: &mut GdnLayer, x: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let n = cfg.hidden_size;
        let s_dim = cfg.ssm_state; // 128
        let hk = cfg.ssm_k_heads; // 16
        let hv = cfg.ssm_v_heads; // 32
        let conv_c = cfg.ssm_conv_channels; // 8192
        let dc = cfg.ssm_d_conv; // 4
        let qk_dim = hk * s_dim; // 2048
        let v_dim = hv * s_dim; // 4096

        let qkv_w = self.wl(layer, "attn_qkv.weight")?;
        let z_w = self.wl(layer, "attn_gate.weight")?;
        let out_w = self.wl(layer, "ssm_out.weight")?;
        let alpha_w = self.wl(layer, "ssm_alpha.weight")?;
        let beta_w = self.wl(layer, "ssm_beta.weight")?;
        let conv_w = self.wl(layer, "ssm_conv1d.weight")?.dequant_all()?;
        let ssm_norm = self.wl(layer, "ssm_norm.weight")?.dequant_all()?;
        let dt = self.wl(layer, "ssm_dt.bias")?.dequant_all()?;
        let ssm_a = self.wl(layer, "ssm_a")?.dequant_all()?;

        let qkv = qkv_w.gemv_vec(x)?;
        let z = z_w.gemv_vec(x)?;
        let alpha = alpha_w.gemv_vec(x)?;
        let beta_raw = beta_w.gemv_vec(x)?;
        if qkv.len() != conv_c || z.len() != v_dim || alpha.len() != hv || beta_raw.len() != hv {
            return Err(format!(
                "gdn L{layer}: shapes qkv {} z {} alpha {} beta {}",
                qkv.len(),
                z.len(),
                alpha.len(),
                beta_raw.len()
            ));
        }

        // conv: out[c] = sum_{i<3} state[i][c]*w[i] + x[c]*w[3]; state slides
        let mut h = vec![0f32; conv_c];
        for c in 0..conv_c {
            let w = &conv_w[c * dc..(c + 1) * dc];
            let mut acc = 0f32;
            for i in 0..dc - 1 {
                acc += st.conv[i * conv_c + c] * w[i];
            }
            acc += qkv[c] * w[dc - 1];
            h[c] = silu(acc);
        }
        for i in 0..dc - 2 {
            for c in 0..conv_c {
                st.conv[i * conv_c + c] = st.conv[(i + 1) * conv_c + c];
            }
        }
        for c in 0..conv_c {
            st.conv[(dc - 2) * conv_c + c] = qkv[c];
        }

        // L2 norm q,k (not v), then q scaled by 1/sqrt(S)
        let mut q = h[..qk_dim].to_vec();
        let mut k = h[qk_dim..2 * qk_dim].to_vec();
        for head in 0..hk {
            l2_norm_row(&mut q[head * s_dim..(head + 1) * s_dim], cfg.rms_eps);
            l2_norm_row(&mut k[head * s_dim..(head + 1) * s_dim], cfg.rms_eps);
        }
        let q_scale = 1.0f32 / (s_dim as f32).sqrt();
        for v in q.iter_mut() {
            *v *= q_scale;
        }
        let v = &h[2 * qk_dim..2 * qk_dim + v_dim];

        // gates
        let mut gate = vec![0f32; hv];
        let mut beta = vec![0f32; hv];
        for i in 0..hv {
            gate[i] = ssm_a[i] * softplus(alpha[i] + dt[i]);
            beta[i] = sigmoid(beta_raw[i]);
        }

        // recurrence
        let mut o = vec![0f32; v_dim];
        let mut sk = vec![0f32; s_dim];
        for head in 0..hv {
            let kh = head % hk;
            let dec = gate[head].exp();
            let col = &mut st.state[head * s_dim * s_dim..(head + 1) * s_dim * s_dim];
            for v0 in col.iter_mut() {
                *v0 *= dec;
            }
            let k_row = &k[kh * s_dim..(kh + 1) * s_dim];
            sk.fill(0.0);
            for i in 0..s_dim {
                let ki = k_row[i];
                let row = &col[i * s_dim..(i + 1) * s_dim];
                for j in 0..s_dim {
                    sk[j] += row[j] * ki;
                }
            }
            let b = beta[head];
            let mut d = vec![0f32; s_dim];
            for j in 0..s_dim {
                d[j] = (v[head * s_dim + j] - sk[j]) * b;
            }
            let out_h = &mut o[head * s_dim..(head + 1) * s_dim];
            for j in out_h.iter_mut() {
                *j = 0.0;
            }
            let q_row = &q[kh * s_dim..(kh + 1) * s_dim];
            for i in 0..s_dim {
                let ki = k_row[i];
                let qi = q_row[i];
                let row = &mut col[i * s_dim..(i + 1) * s_dim];
                for j in 0..s_dim {
                    let sv = row[j] + ki * d[j];
                    row[j] = sv;
                    out_h[j] += sv * qi;
                }
            }
        }

        // y = rms_norm(o) * ssm_norm * sigmoid(z)
        let mut y = vec![0f32; v_dim];
        for head in 0..hv {
            let o_row = &o[head * s_dim..(head + 1) * s_dim];
            let ss: f64 = o_row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = (1.0 / (ss / s_dim as f64 + cfg.rms_eps as f64).sqrt()) as f32;
            for j in 0..s_dim {
                let zz = sigmoid(z[head * s_dim + j]);
                y[head * s_dim + j] = round_bf16(o_row[j] * inv * ssm_norm[j] * zz);
            }
        }
        let mut out = out_w.gemv_vec(&y)?;
        round_bf16_inplace(&mut out);
        Ok(out)
    }

    // ------------------------------------------------------------------ QSA

    fn qsa_layer(&self, layer: usize, st: &mut QsaLayer, x: &[f32], pos: usize) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let n = cfg.hidden_size;
        let nh = cfg.n_head; // 16
        let nkv = cfg.n_head_kv; // 2
        let hd = cfg.head_dim; // 256
        let n_rot = cfg.n_rot; // 64
        let ikh = cfg.idx_heads; // 4
        let idim = cfg.idx_dim; // 128
        let rblock = cfg.idx_block; // 4
        let n_kv = pos + 1;

        let q_w = self.wl(layer, "attn_q.weight")?;
        let k_w = self.wl(layer, "attn_k.weight")?;
        let v_w = self.wl(layer, "attn_v.weight")?;
        let o_w = self.wl(layer, "attn_output.weight")?;
        let qn = self.wl(layer, "attn_q_norm.weight")?.dequant_all()?;
        let kn = self.wl(layer, "attn_k_norm.weight")?.dequant_all()?;
        let iq_w = self.wl(layer, "indexer.q_proj.weight")?;
        let ik_w = self.wl(layer, "indexer.k_proj.weight")?;
        let iqn = self.wl(layer, "indexer.q_norm.weight")?.dequant_all()?;
        let ikn = self.wl(layer, "indexer.k_norm.weight")?.dequant_all()?;

        let q_full = q_w.gemv_vec(x)?;
        if q_full.len() != nh * 2 * hd {
            return Err(format!("qsa L{layer}: attn_q returned {}", q_full.len()));
        }
        let mut kcur = k_w.gemv_vec(x)?;
        let vcur = v_w.gemv_vec(x)?;
        if kcur.len() != nkv * hd || vcur.len() != nkv * hd {
            return Err(format!("qsa L{layer}: k/v shape {} {}", kcur.len(), vcur.len()));
        }
        let mut raw = ik_w.gemv_vec(x)?;
        let mut q_idx = iq_w.gemv_vec(x)?;
        if raw.len() != idim || q_idx.len() != ikh * idim {
            return Err(format!("qsa L{layer}: indexer shape {} {}", raw.len(), q_idx.len()));
        }

        // K: per-head weighted RMS + rope(pos); V untouched
        for h in 0..nkv {
            let row = &mut kcur[h * hd..(h + 1) * hd];
            rmsnorm_weighted(row, &kn, cfg.rms_eps);
            rope_neox(row, n_rot, pos, cfg.rope_theta);
        }
        // q: first half of each head's 2*hd block; gate = second half raw
        let mut qn_vec = vec![0f32; nh * hd];
        for h in 0..nh {
            let src = &q_full[h * 2 * hd..h * 2 * hd + hd];
            let dst = &mut qn_vec[h * hd..(h + 1) * hd];
            dst.copy_from_slice(src);
            rmsnorm_weighted(dst, &qn, cfg.rms_eps);
            rope_neox(dst, n_rot, pos, cfg.rope_theta);
        }
        // indexer q: per-head weighted RMS (128) + rope(pos)
        for h in 0..ikh {
            let row = &mut q_idx[h * idim..(h + 1) * idim];
            rmsnorm_weighted(row, &iqn, cfg.rms_eps);
            rope_neox(row, n_rot, pos, cfg.rope_theta);
        }

        // append to cache
        st.k.extend_from_slice(&kcur);
        st.v.extend_from_slice(&vcur);
        st.raw.extend_from_slice(&raw);
        let n_bid = n_kv / rblock;

        // pooled block keys (mean raw -> norm -> rope(block first pos)) and spare dead key
        let mut pooled = vec![0f32; n_bid * idim];
        for b in 0..n_bid {
            let mut m = vec![0f32; idim];
            for i in 0..rblock {
                let r = &st.raw[(b * rblock + i) * idim..(b * rblock + i + 1) * idim];
                for d in 0..idim {
                    m[d] += r[d];
                }
            }
            for v in m.iter_mut() {
                *v /= rblock as f32;
            }
            rmsnorm_weighted(&mut m, &ikn, cfg.rms_eps);
            rope_neox(&mut m, n_rot, (b * rblock) as usize, cfg.rope_theta);
            pooled[b * idim..(b + 1) * idim].copy_from_slice(&m);
        }
        let mut dead = st.raw[0..idim].to_vec();
        rmsnorm_weighted(&mut dead, &ikn, cfg.rms_eps);
        rope_neox(&mut dead, n_rot, 0, cfg.rope_theta);

        // indexer scores per cell
        let mut scores = vec![0f32; n_kv];
        let tail_start = n_bid * rblock;
        for j in 0..n_kv {
            let cb = (j / rblock).min(n_bid);
            let key = if cb < n_bid {
                &pooled[cb * idim..(cb + 1) * idim]
            } else {
                &dead[..]
            };
            let mut sc = 0f32;
            for h in 0..ikh {
                let d = dot(&q_idx[h * idim..(h + 1) * idim], key);
                sc += d.max(0.0);
            }
            if j >= tail_start {
                sc += 1e9;
            }
            scores[j] = sc;
        }
        let width = n_kv.min(cfg.idx_top_k + rblock - 1);
        let ids: Vec<usize> = if width >= n_kv {
            (0..n_kv).collect()
        } else {
            let mut idx: Vec<usize> = (0..n_kv).collect();
            idx.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            idx.truncate(width);
            idx.sort_unstable();
            idx
        };

        // attention over the selected cells, GQA with q / (nh/nkv)
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut attn = vec![0f32; nh * hd];
        let group = nh / nkv;
        let mut logits = vec![0f32; ids.len()];
        for h in 0..nh {
            let kv = h / group;
            let qh = &qn_vec[h * hd..(h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for (t, &id) in ids.iter().enumerate() {
                let krow = &st.k[id * nkv * hd + kv * hd..id * nkv * hd + (kv + 1) * hd];
                let s = dot(qh, krow) * scale;
                logits[t] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0f32;
            for v in logits.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            let out_row = &mut attn[h * hd..(h + 1) * hd];
            out_row.fill(0.0);
            for (t, &id) in ids.iter().enumerate() {
                let w = logits[t] * inv;
                let vrow = &st.v[id * nkv * hd + kv * hd..id * nkv * hd + (kv + 1) * hd];
                for d in 0..hd {
                    out_row[d] += w * vrow[d];
                }
            }
            let gbase = h * 2 * hd + hd;
            for d in 0..hd {
                out_row[d] = round_bf16(out_row[d] * sigmoid(q_full[gbase + d]));
            }
        }
        let mut out = o_w.gemv_vec(&attn)?;
        round_bf16_inplace(&mut out);
        Ok(out)
    }

    // ------------------------------------------------------------------ MoE

    fn moe_layer(&self, layer: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;
        let topk = cfg.n_expert_used;

        // router
        let router_w = self.wl(layer, "ffn_gate_inp.weight")?;
        let mut logits = router_w.gemv_bf16_weights(x)?;
        if logits.len() != cfg.n_expert {
            return Err(format!("moe L{layer}: router {} != {}", logits.len(), cfg.n_expert));
        }
        softmax_inplace(&mut logits);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let sel = &order[..topk];
        let wsum: f32 = sel.iter().map(|&e| logits[e]).sum();
        let weights: Vec<f32> = sel.iter().map(|&e| logits[e] / wsum).collect();

        // shared expert
        let sg_w = self.wl(layer, "ffn_gate_shexp.weight")?;
        let su_w = self.wl(layer, "ffn_up_shexp.weight")?;
        let sd_w = self.wl(layer, "ffn_down_shexp.weight")?;
        let gil_w = self.wl(layer, "ffn_gate_inp_shexp.weight")?.dequant_all()?;
        let mut gil = gil_w;
        round_bf16_inplace(&mut gil);
        let g_gate = sigmoid(dot(x, &gil));
        let sg = sg_w.gemv_vec(x)?;
        let su = su_w.gemv_vec(x)?;
        if sg.len() != ff || su.len() != ff {
            return Err(format!("moe L{layer}: shared gate/up {} {}", sg.len(), su.len()));
        }
        let mut act = vec![0f32; ff];
        for i in 0..ff {
            act[i] = round_bf16(silu(sg[i]) * su[i]);
        }
        let mut y = sd_w.gemv_vec(&act)?;
        for v in y.iter_mut() {
            *v = *v * g_gate;
        }

        // routed experts
        let gate_exps = self.wl(layer, "ffn_gate_exps.weight")?;
        let up_exps = self.wl(layer, "ffn_up_exps.weight")?;
        let down_exps = self.wl(layer, "ffn_down_exps.weight")?;
        for (si, &e) in sel.iter().enumerate() {
            let ge = gate_exps.rows(e * ff, ff);
            let ue = up_exps.rows(e * ff, ff);
            let de = down_exps.rows(e * n, n);
            let mut g = ge.gemv_vec(x)?;
            let u = ue.gemv_vec(x)?;
            for i in 0..ff {
                g[i] = round_bf16(silu(g[i]) * u[i]);
            }
            let d = de.gemv_vec(&g)?;
            let w = weights[si];
            for i in 0..n {
                y[i] += w * d[i];
            }
        }
        round_bf16_inplace(&mut y);
        Ok(y)
    }

    // ------------------------------------------------------------- forward

    pub fn forward_token(&self, s: &mut Session, token: i32) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let pos = s.pos;
        let n = cfg.hidden_size;

        // embedding
        let emb_w = self.w("token_embd.weight")?;
        let mut emb = vec![0f32; n];
        if token < 0 || token as usize >= emb_w.nrows {
            return Err(format!("token {token} outside vocab {}", emb_w.nrows));
        }
        emb_w.dequant_row(token as usize, &mut emb)?;
        round_bf16_inplace(&mut emb);
        let mut r = vec![0f32; cfg.hc * n];
        for c in 0..cfg.hc {
            r[c * n..(c + 1) * n].copy_from_slice(&emb);
        }
        s.last_token = Some(token);
        let prof = std::env::var("HAOMANA_PROFILE").is_ok();
        let trace = std::env::var("HAOMANA_TRACE").is_ok();
        let (mut t_ple, mut t_gr, mut t_gdn, mut t_qsa, mut t_moe, mut t_head) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);

        let mut gi = 0usize;
        let mut qi = 0usize;
        for layer in 0..cfg.n_layer {
            if cfg.ple_layer == Some(layer) {
                let t = std::time::Instant::now();
                self.ple_update(s, &mut r, pos)?;
                t_ple += t.elapsed().as_secs_f64();
            }
            let t = std::time::Instant::now();
            let (mixed, inject) = self.gr_read(&format!("blk.{layer}.hc_attn_"), &r, true)?;
            let block_out = if cfg.recurrent_layers[layer] {
                t_gr += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let out = self.gdn_layer(layer, &mut s.gdn[gi], &mixed)?;
                t_gdn += t.elapsed().as_secs_f64();
                gi += 1;
                out
            } else {
                t_gr += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let out = self.qsa_layer(layer, &mut s.qsa[qi], &mixed, pos)?;
                t_qsa += t.elapsed().as_secs_f64();
                qi += 1;
                out
            };
            gr_write(&mut r, &block_out, &inject, cfg);

            let t = std::time::Instant::now();
            let (mixed2, inject2) = self.gr_read(&format!("blk.{layer}.hc_ffn_"), &r, true)?;
            t_gr += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let block_out2 = self.moe_layer(layer, &mixed2)?;
            t_moe += t.elapsed().as_secs_f64();
            gr_write(&mut r, &block_out2, &inject2, cfg);
            if trace {
                let norm: f64 = r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                eprintln!(
                    "[trace-cpu] L{layer} attn0={:.6} ffn0={:.6} r0={:.6} r1={:.6} |r|={:.4}",
                    block_out[0], block_out2[0], r[0], r[1], norm
                );
            }
        }
        let t = std::time::Instant::now();
        let (mixed_final, _) = self.gr_read("output_hc_", &r, false)?;
        let mut mf = mixed_final;
        round_bf16_inplace(&mut mf);
        let head = self.w("output.weight")?;
        let logits = head.gemv_vec(&mf)?;
        t_head += t.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "[prof] pos={pos} ple={:.3} gr={:.3} gdn={:.3} qsa={:.3} moe={:.3} head={:.3} total={:.3}",
                t_ple, t_gr, t_gdn, t_qsa, t_moe, t_head,
                t_ple + t_gr + t_gdn + t_qsa + t_moe + t_head
            );
        }

        s.tokens.push(token);
        s.pos = pos + 1;
        round_bf16_inplace(&mut r);
        s.last_r = r;
        Ok(logits)
    }
}

/// Silly marker type kept private; see ple_update.
struct GroupedRmsRenormGuard;

pub(crate) fn grouped_norm(x: &[f32], gamma: &[f32], groups: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; groups * dim];
    for g in 0..groups {
        let row = &x[g * dim..(g + 1) * dim];
        let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (1.0 / (ss / dim as f64 + eps as f64).sqrt()) as f32;
        for d in 0..dim {
            out[g * dim + d] = row[d] * inv * gamma[g * dim + d];
        }
    }
    out
}

pub(crate) fn rmsnorm_weighted(x: &mut [f32], gamma: &[f32], eps: f32) {
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = (1.0 / (ss / n as f64 + eps as f64).sqrt()) as f32;
    for i in 0..n {
        x[i] = x[i] * inv * gamma[i];
    }
}

pub(crate) fn l2_norm_row(x: &mut [f32], eps: f32) {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = (1.0 / (ss + eps as f64).sqrt()) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// NEOX partial RoPE on the first `n_rot` dims of `row`: pairs (i, i + n_rot/2).
pub(crate) fn rope_neox(row: &mut [f32], n_rot: usize, pos: usize, theta: f32) {
    let half = n_rot / 2;
    let posf = pos as f64;
    for i in 0..half {
        let inv = (theta as f64).powf(-2.0 * i as f64 / n_rot as f64);
        let ang = posf * inv;
        let (sin, cos) = ang.sin_cos();
        let (c, s) = (cos as f32, sin as f32);
        let a = row[i];
        let b = row[i + half];
        row[i] = a * c - b * s;
        row[i + half] = a * s + b * c;
    }
}

pub(crate) fn softmax_inplace(x: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub(crate) fn gr_write(r: &mut [f32], block_out: &[f32], inject: &[f32], cfg: &ModelConfig) {
    let n = cfg.hidden_size;
    for c in 0..cfg.hc {
        let w = 2.0 * sigmoid(inject[c] / cfg.hc as f32);
        for d in 0..n {
            r[c * n + d] = round_bf16(r[c * n + d] + block_out[d] * w);
        }
    }
}

// ------------------------------------------------------------------ state

pub struct GdnLayer {
    pub conv: Vec<f32>,  // (d_conv-1, C) oldest first
    pub state: Vec<f32>, // (hv, S, S)
}

pub struct QsaLayer {
    pub k: Vec<f32>,   // [token][nkv][hd]
    pub v: Vec<f32>,   // [token][nkv][hd]
    pub raw: Vec<f32>, // [token][idim] raw indexer keys
}

pub struct Session {
    pub pos: usize,
    pub tokens: Vec<i32>,
    pub last_token: Option<i32>,
    pub gdn: Vec<GdnLayer>,
    pub qsa: Vec<QsaLayer>,
    pub ple_ring: Vec<f32>, // (conv_kernel-1)*dilation rows x hc*n_embd
    pub ple_head: usize,
    pub last_r: Vec<f32>,
    /// Identity of the device-side recurrent state this session refers to
    /// (set by the GPU backend; 0 means no device state yet).
    pub gpu_tag: u64,
}

impl Session {
    pub fn new(m: &Model) -> Self {
        let cfg = &m.cfg;
        let s_dim = cfg.ssm_state;
        let hv = cfg.ssm_v_heads;
        let conv_c = cfg.ssm_conv_channels;
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        for &rec in &cfg.recurrent_layers {
            if rec {
                gdn.push(GdnLayer {
                    conv: vec![0f32; (cfg.ssm_d_conv - 1) * conv_c],
                    state: vec![0f32; hv * s_dim * s_dim],
                });
            } else {
                qsa.push(QsaLayer { k: Vec::new(), v: Vec::new(), raw: Vec::new() });
            }
        }
        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_dilation;
        Session {
            pos: 0,
            tokens: Vec::new(),
            last_token: None,
            gdn,
            qsa,
            ple_ring: vec![0f32; state_len * cfg.hc * cfg.hidden_size],
            ple_head: 0,
            last_r: Vec::new(),
            gpu_tag: 0,
        }
    }

    /// Reset all recurrent state for a new sequence.
    pub fn reset(&mut self, m: &Model) {
        *self = Session::new(m);
    }
}
