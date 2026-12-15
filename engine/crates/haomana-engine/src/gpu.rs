//! GPU engine path (plan A): Rust host + Level Zero AOT kernels.
//!
//! Dense weights are uploaded once and stay resident in device memory; the MoE
//! expert weights (16 GiB total, only 8 of 256 used per layer) are streamed
//! per token into a small device staging buffer. Every matvec runs on the GPU
//! through the quantised AOT kernels in `kernels/src/haomana.cl`
//! (BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS). Control flow, norms, gates and the delta
//! / attention recurrences stay on the host in this first version.

use crate::cpu::{self, GdnLayer, Model, QsaLayer, Session};
use crate::weight::{dot, round_bf16, round_bf16_inplace, sigmoid, silu, softplus, Weight};
use haomana_gguf::{dequant, Gguf};
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::time::Instant;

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

#[derive(Clone, Copy)]
struct LayerW {
    hc_attn_down: DevWeight,
    hc_attn_up: DevWeight,
    hc_attn_inject: DevWeight,
    hc_ffn_down: DevWeight,
    hc_ffn_up: DevWeight,
    hc_ffn_inject: DevWeight,
    attn: AttnW,
    moe: MoeW,
}

struct GdnHost {
    conv_w: Vec<f32>,
    ssm_norm: Vec<f32>,
    dt: Vec<f32>,
    ssm_a: Vec<f32>,
}

struct QsaHost {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    iq_norm: Vec<f32>,
    ik_norm: Vec<f32>,
}

struct LayerHost {
    hc_attn_norm: Vec<f32>,
    hc_ffn_norm: Vec<f32>,
    gdn: Option<GdnHost>,
    qsa: Option<QsaHost>,
    shexp_gate_in: Vec<f32>,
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
    ff: usize,
    hidden: usize,
}

struct PleDev {
    key: DevWeight,
    value: DevWeight,
}

struct PleHost {
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv_w: Vec<f32>,
}

struct Task {
    w_ptr: u64,
    ty: u32,
    n: usize,
    k: usize,
    x_off: usize,
    y_off: usize,
}

fn kernel_for(ty: u32) -> Result<&'static str, String> {
    match ty {
        30 => Ok("hm_gemv_bf16"),
        8 => Ok("hm_gemv_q8_0"),
        12 => Ok("hm_gemv_q4_k"),
        13 => Ok("hm_gemv_q5_k"),
        14 => Ok("hm_gemv_q6_k"),
        23 => Ok("hm_gemv_iq4_xs"),
        other => Err(format!("no GPU GEMV kernel for ggml type {other}")),
    }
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

/// GPU-backed Qwen4-Exp model.
pub struct GpuModel {
    pub model: Model,
    be: L0Backend,
    layers: Vec<LayerW>,
    hosts: Vec<LayerHost>,
    expert_info: Vec<ExpertInfo>,
    head: DevWeight,
    out_hc_norm: Vec<f32>,
    out_hc_down: DevWeight,
    out_hc_up: DevWeight,
    ple: Option<PleDev>,
    ple_host: Option<PleHost>,
    dev_x: u64,
    dev_y: u64,
    dev_x_bytes: usize,
    dev_y_bytes: usize,
    pinned_exp: u64,
    pinned_exp_bytes: usize,
    pub dense_bytes: usize,
    // Expert VRAM cache: one slot per (layer, expert) record [gate|up|down].
    slot_bytes: usize,
    cache_slots: usize,
    dev_cache: u64,
    cache_map: RefCell<HashMap<u32, usize>>,
    cache_slot_key: RefCell<Vec<Option<u32>>>,
    cache_ref: RefCell<Vec<bool>>,
    cache_hand: Cell<usize>,
    cache_hits: Cell<u64>,
    cache_misses: Cell<u64>,
}

impl GpuModel {
    pub fn load(trunk: impl AsRef<std::path::Path>, ple_path: Option<impl AsRef<std::path::Path>>) -> Result<Self, String> {
        let t0 = Instant::now();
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
        let mut hosts = Vec::with_capacity(cfg.n_layer);
        let mut expert_info = Vec::with_capacity(cfg.n_layer);
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;

        for layer in 0..cfg.n_layer {
            let up = |suffix: &str| -> Result<DevWeight, String> {
                let name = format!("blk.{layer}.{suffix}");
                let w = upload_weight(&be, g, &name, false)?;
                Ok(w)
            };
            let hc_attn_down = up("hc_attn_down.weight")?;
            let hc_attn_up = up("hc_attn_up.weight")?;
            let hc_attn_inject = up("hc_attn_inject.weight")?;
            let hc_ffn_down = up("hc_ffn_down.weight")?;
            let hc_ffn_up = up("hc_ffn_up.weight")?;
            let hc_ffn_inject = up("hc_ffn_inject.weight")?;

            let (attn, gdn_host, qsa_host) = if cfg.recurrent_layers[layer] {
                let qkv = up("attn_qkv.weight")?;
                let gate = up("attn_gate.weight")?;
                let out = up("ssm_out.weight")?;
                let alpha = up("ssm_alpha.weight")?;
                let beta = up("ssm_beta.weight")?;
                let gh = GdnHost {
                    conv_w: host_vec(g, &format!("blk.{layer}.ssm_conv1d.weight"))?,
                    ssm_norm: host_vec(g, &format!("blk.{layer}.ssm_norm.weight"))?,
                    dt: host_vec(g, &format!("blk.{layer}.ssm_dt.bias"))?,
                    ssm_a: host_vec(g, &format!("blk.{layer}.ssm_a"))?,
                };
                (AttnW::Gdn { qkv, gate, out, alpha, beta }, Some(gh), None)
            } else {
                let q = up("attn_q.weight")?;
                let k = up("attn_k.weight")?;
                let v = up("attn_v.weight")?;
                let o = up("attn_output.weight")?;
                let iq = up("indexer.q_proj.weight")?;
                let ik = up("indexer.k_proj.weight")?;
                let qh = QsaHost {
                    q_norm: host_vec(g, &format!("blk.{layer}.attn_q_norm.weight"))?,
                    k_norm: host_vec(g, &format!("blk.{layer}.attn_k_norm.weight"))?,
                    iq_norm: host_vec(g, &format!("blk.{layer}.indexer.q_norm.weight"))?,
                    ik_norm: host_vec(g, &format!("blk.{layer}.indexer.k_norm.weight"))?,
                };
                (AttnW::Qsa { q, k, v, o, iq, ik }, None, Some(qh))
            };

            let router = upload_weight(&be, g, &format!("blk.{layer}.ffn_gate_inp.weight"), true)?;
            let sgate = up("ffn_gate_shexp.weight")?;
            let sup = up("ffn_up_shexp.weight")?;
            let sdown = up("ffn_down_shexp.weight")?;
            let moe = MoeW { router, gate: sgate, up: sup, down: sdown };

            let host = LayerHost {
                hc_attn_norm: host_vec(g, &format!("blk.{layer}.hc_attn_norm.weight"))?,
                hc_ffn_norm: host_vec(g, &format!("blk.{layer}.hc_ffn_norm.weight"))?,
                gdn: gdn_host,
                qsa: qsa_host,
                shexp_gate_in: host_vec(g, &format!("blk.{layer}.ffn_gate_inp_shexp.weight"))?,
            };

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
            let gate_bytes = gate_rows * dequant::row_byte_size(gate_ty, gate_k).unwrap();
            let up_bytes = up_rows * dequant::row_byte_size(up_ty, up_k).unwrap();
            let down_bytes = down_rows * dequant::row_byte_size(down_ty, down_k).unwrap();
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
                attn,
                moe,
            });
            hosts.push(host);
        }

        let head = upload_weight(&be, g, "output.weight", false)?;
        let out_hc_norm = host_vec(g, "output_hc_norm.weight")?;
        let out_hc_down = upload_weight(&be, g, "output_hc_down.weight", false)?;
        let out_hc_up = upload_weight(&be, g, "output_hc_up.weight", false)?;

        let (ple, ple_host) = if let Some(pl) = cfg.ple_layer {
            let key = upload_weight(&be, g, &format!("blk.{pl}.ple_key.weight"), false)?;
            let value = upload_weight(&be, g, &format!("blk.{pl}.ple_value.weight"), false)?;
            let ph = PleHost {
                norm_key: host_vec(g, &format!("blk.{pl}.ple_norm_key.weight"))?,
                norm_query: host_vec(g, &format!("blk.{pl}.ple_norm_query.weight"))?,
                norm_conv: host_vec(g, &format!("blk.{pl}.ple_norm_conv.weight"))?,
                conv_w: host_vec(g, &format!("blk.{pl}.ple_conv1d.weight"))?,
            };
            (Some(PleDev { key, value }), Some(ph))
        } else {
            (None, None)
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
        let slot_bytes = expert_info[0].gate_bytes + expert_info[0].up_bytes + expert_info[0].down_bytes;
        let pinned_exp_bytes = topk * slot_bytes;
        let dev_x_bytes = 1usize << 20; // 1 MiB (max x blob: 8192 f32)
        let dev_y_bytes = 1usize << 21; // 2 MiB (max y: 248320 f32 logits)
        let dev_x = be.alloc_device(dev_x_bytes).map_err(|e| format!("alloc dev_x: {e}"))?;
        let dev_y = be.alloc_device(dev_y_bytes).map_err(|e| format!("alloc dev_y: {e}"))?;
        let pinned_exp = be.alloc_host_pinned(pinned_exp_bytes).map_err(|e| format!("alloc pinned experts: {e}"))?;

        // Expert VRAM cache: fill the remaining VRAM with as many expert slots as fit.
        // 4096 slots = 6.5 GiB (+1.92 GiB dense) leaves headroom under the 9.71 GiB heap.
        let mut cache_slots = 0usize;
        let mut dev_cache = 0u64;
        for want in [4608usize, 4096, 3072, 2048, 1024, 256, 64] {
            let bytes = want * slot_bytes;
            match be.alloc_device(bytes) {
                Ok(p) => {
                    cache_slots = want;
                    dev_cache = p;
                    break;
                }
                Err(e) => eprintln!("[gpu] expert cache alloc {want} slots failed: {e}"),
            }
        }
        if cache_slots == 0 {
            return Err("cannot allocate any expert cache slots".into());
        }
        // Warm up every kernel once at load so the first request does not pay any
        // lazy module/pipeline setup (measured: first IQ4_XS/Q4_K launch +270 ms).
        {
            let wk = 256usize;
            let wn = 8usize;
            let wx = vec![0f32; wk];
            let dx = be.alloc_device(wk * 4).map_err(|e| format!("warmup dx: {e}"))?;
            let dy = be.alloc_device(wn * 4).map_err(|e| format!("warmup dy: {e}"))?;
            let dw = be.alloc_device(8192).map_err(|e| format!("warmup dw: {e}"))?;
            let zeros = vec![0u8; 8192];
            be.copy_h2d(dx, wx.as_ptr() as *const u8, wk * 4).map_err(|e| e.to_string())?;
            be.copy_h2d(dw, zeros.as_ptr(), zeros.len()).map_err(|e| e.to_string())?;
            for name in [
                "hm_gemv_bf16",
                "hm_gemv_q8_0",
                "hm_gemv_q4_k",
                "hm_gemv_q5_k",
                "hm_gemv_q6_k",
                "hm_gemv_iq4_xs",
            ] {
                be.launch(
                    name,
                    &[
                        KernelArg::Ptr(dy),
                        KernelArg::Ptr(dx),
                        KernelArg::Ptr(dw),
                        KernelArg::U32(wn as u32),
                        KernelArg::U32(wk as u32),
                    ],
                    [wn as u32, 1, 1],
                )
                .map_err(|e| format!("warmup {name}: {e}"))?;
            }
            be.sync_inner().map_err(|e| e.to_string())?;
            let _ = be.free(dx);
            let _ = be.free(dy);
            let _ = be.free(dw);
        }

        let cache_map = RefCell::new(HashMap::new());
        let cache_slot_key = RefCell::new(vec![None; cache_slots]);
        let cache_ref = RefCell::new(vec![false; cache_slots]);
        let cache_hand = Cell::new(0usize);

        eprintln!(
            "[gpu] dense weights resident: {:.2} GiB; expert cache: {} slots x {:.2} MiB = {:.2} GiB ({} of {} experts); staging {:.2} MiB; load {:.2}s",
            dense_bytes as f64 / 1073741824.0,
            cache_slots,
            slot_bytes as f64 / 1048576.0,
            (cache_slots * slot_bytes) as f64 / 1073741824.0,
            cache_slots,
            cfg.n_layer * cfg.n_expert,
            pinned_exp_bytes as f64 / 1048576.0,
            t0.elapsed().as_secs_f32()
        );
        Ok(GpuModel {
            model,
            be,
            layers,
            hosts,
            expert_info,
            head,
            out_hc_norm,
            out_hc_down,
            out_hc_up,
            ple,
            ple_host,
            dev_x,
            dev_y,
            dev_x_bytes,
            dev_y_bytes,
            pinned_exp,
            pinned_exp_bytes,
            dense_bytes,
            slot_bytes,
            cache_slots,
            dev_cache,
            cache_map,
            cache_slot_key,
            cache_ref,
            cache_hand,
            cache_hits: Cell::new(0),
            cache_misses: Cell::new(0),
        })
    }

    fn gemv_batch(&self, x: &[f32], ws: &[DevWeight]) -> Result<Vec<Vec<f32>>, String> {
        let mut tasks = Vec::with_capacity(ws.len());
        let mut off = 0usize;
        for w in ws {
            if w.k != x.len() {
                return Err(format!("gemv K mismatch: x {} vs W K {}", x.len(), w.k));
            }
            tasks.push(Task { w_ptr: w.ptr, ty: w.ty, n: w.n, k: w.k, x_off: 0, y_off: off });
            off += w.n;
        }
        let out = self.run_tasks(x, &tasks, off)?;
        let mut res = Vec::with_capacity(ws.len());
        let mut pos = 0;
        for w in ws {
            res.push(out[pos..pos + w.n].to_vec());
            pos += w.n;
        }
        Ok(res)
    }

    fn gemv1(&self, x: &[f32], w: &DevWeight) -> Result<Vec<f32>, String> {
        Ok(self.gemv_batch(x, &[*w])?.pop().unwrap())
    }

    fn run_tasks(&self, x: &[f32], tasks: &[Task], total_y: usize) -> Result<Vec<f32>, String> {
        let x_bytes = x.len() * 4;
        if x_bytes > self.dev_x_bytes {
            return Err(format!("x blob {x_bytes} B > dev_x {}", self.dev_x_bytes));
        }
        if total_y * 4 > self.dev_y_bytes {
            return Err(format!("y {total_y} f32 > dev_y capacity {}", self.dev_y_bytes / 4));
        }
        if x_bytes > 0 {
            self.be
                .copy_h2d_async(self.dev_x, x.as_ptr() as *const u8, x_bytes)
                .map_err(|e| e.to_string())?;
        }
        // Copies and kernels can be reordered across the copy/compute engines
        // without an explicit barrier (measured on B570: launch+d2h raced 19/20).
        self.be.append_barrier().map_err(|e| e.to_string())?;
        let mut max_y = 0usize;
        for t in tasks {
            if t.y_off + t.n > self.dev_y_bytes / 4 {
                return Err("task y range exceeds dev_y".into());
            }
            if (t.x_off + t.k) * 4 > self.dev_x_bytes {
                return Err("task x range exceeds dev_x".into());
            }
            let name = kernel_for(t.ty)?;
            let y_ptr = self.dev_y + (t.y_off as u64) * 4;
            let x_ptr = self.dev_x + (t.x_off as u64) * 4;
            self.be
                .launch(
                    name,
                    &[
                        KernelArg::Ptr(y_ptr),
                        KernelArg::Ptr(x_ptr),
                        KernelArg::Ptr(t.w_ptr),
                        KernelArg::U32(t.n as u32),
                        KernelArg::U32(t.k as u32),
                    ],
                    [t.n as u32, 1, 1],
                )
                .map_err(|e| e.to_string())?;
            max_y = max_y.max(t.y_off + t.n);
        }
        self.be.append_barrier().map_err(|e| e.to_string())?;
        let mut out = vec![0f32; total_y.max(max_y)];
        if !out.is_empty() {
            self.be
                .copy_d2h_async(out.as_mut_ptr() as *mut u8, self.dev_y, out.len() * 4)
                .map_err(|e| e.to_string())?;
        }
        self.be.sync_inner().map_err(|e| e.to_string())?;
        out.truncate(total_y);
        Ok(out)
    }

    // ------------------------------------------------------------------ GR

    fn gr_read(&self, layer: usize, ffn: bool, r: &[f32], with_inject: bool) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let lr = cfg.hc_lr;
        let hc_dim = hc * n;
        let (w_norm, w_down, w_up, w_inject) = if ffn {
            (
                &self.hosts[layer].hc_ffn_norm,
                &self.layers[layer].hc_ffn_down,
                &self.layers[layer].hc_ffn_up,
                &self.layers[layer].hc_ffn_inject,
            )
        } else {
            (
                &self.hosts[layer].hc_attn_norm,
                &self.layers[layer].hc_attn_down,
                &self.layers[layer].hc_attn_up,
                &self.layers[layer].hc_attn_inject,
            )
        };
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

        let mut ws = vec![*w_down];
        if with_inject {
            ws.push(*w_inject);
        }
        let outs = self.gemv_batch(&xq, &ws)?;
        let mut lo: Vec<f32> = outs[0].iter().map(|&v| round_bf16(silu(v / hc as f32))).collect();
        if lo.len() < lr {
            return Err(format!("gr_read: w_down produced {} < hc_lr {lr}", lo.len()));
        }
        lo.truncate(lr);
        let gate = self.gemv1(&lo, w_up)?;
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
        let inject = if with_inject {
            let mut inj = outs[1].clone();
            for v in inj.iter_mut() {
                *v = round_bf16(*v);
            }
            inj
        } else {
            vec![0f32; hc]
        };
        Ok((mixed, inject))
    }

    fn gr_read_output(&self, r: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let hc = cfg.hc;
        let hc_dim = hc * n;
        let lr = cfg.hc_lr;
        let w_norm = &self.out_hc_norm;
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
        let lo_pre = self.gemv1(&xq, &self.out_hc_down)?;
        let mut lo: Vec<f32> = lo_pre.iter().map(|&v| round_bf16(silu(v / hc as f32))).collect();
        lo.truncate(lr);
        let gate = self.gemv1(&lo, &self.out_hc_up)?;
        if gate.len() != hc_dim {
            return Err(format!("output_hc: up produced {} != hc_dim {hc_dim}", gate.len()));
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
        Ok(mixed)
    }

    // ------------------------------------------------------------------ PLE

    fn ple_update(&self, s: &mut Session, r: &mut [f32], _pos: usize) -> Result<(), String> {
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
        let (ple, host) = match (&self.ple, &self.ple_host) {
            (Some(p), Some(h)) => (p, h),
            _ => return Err("PLE: device weights not loaded".into()),
        };
        let outs = self.gemv_batch(&emb, &[ple.key, ple.value])?;
        let key = &outs[0];
        let value = &outs[1];
        if key.len() != hc_dim || value.len() != n {
            return Err(format!("PLE: key {} (want {hc_dim}), value {} (want {n})", key.len(), value.len()));
        }
        let mut key_n = cpu::grouped_norm(key, &host.norm_key, hc, n, cfg.rms_eps);
        let mut query_n = cpu::grouped_norm(r, &host.norm_query, hc, n, cfg.rms_eps);
        round_bf16_inplace(&mut key_n);
        round_bf16_inplace(&mut query_n);
        let mut value_r = value.clone();
        round_bf16_inplace(&mut value_r);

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
        let mut normalized = cpu::grouped_norm(&gated, &host.norm_conv, hc, n, cfg.rms_eps);
        round_bf16_inplace(&mut normalized);

        let state_len = (cfg.ple_conv_kernel - 1) * cfg.ple_dilation;
        let head = s.ple_head;
        let r0 = head;
        let r1 = (head + cfg.ple_dilation) % state_len;
        let r2 = (head + 2 * cfg.ple_dilation) % state_len;
        let ring = &s.ple_ring;
        for c in 0..hc_dim {
            let w = &host.conv_w[c * cfg.ple_conv_kernel..(c + 1) * cfg.ple_conv_kernel];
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
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let s_dim = cfg.ssm_state;
        let hk = cfg.ssm_k_heads;
        let hv = cfg.ssm_v_heads;
        let conv_c = cfg.ssm_conv_channels;
        let dc = cfg.ssm_d_conv;
        let qk_dim = hk * s_dim;
        let v_dim = hv * s_dim;

        let (qkv_w, z_w, out_w, alpha_w, beta_w) = match self.layers[layer].attn {
            AttnW::Gdn { qkv, gate, out, alpha, beta } => (qkv, gate, out, alpha, beta),
            _ => return Err(format!("gdn_layer called on non-recurrent layer {layer}")),
        };
        let hw = self.hosts[layer].gdn.as_ref().ok_or_else(|| format!("L{layer}: missing GDN host weights"))?;
        let outs = self.gemv_batch(x, &[qkv_w, z_w, alpha_w, beta_w])?;
        let qkv = &outs[0];
        let z = &outs[1];
        let alpha = &outs[2];
        let beta_raw = &outs[3];
        if qkv.len() != conv_c || z.len() != v_dim || alpha.len() != hv || beta_raw.len() != hv {
            return Err(format!(
                "gdn L{layer}: shapes qkv {} z {} alpha {} beta {}",
                qkv.len(),
                z.len(),
                alpha.len(),
                beta_raw.len()
            ));
        }

        let mut h = vec![0f32; conv_c];
        for c in 0..conv_c {
            let w = &hw.conv_w[c * dc..(c + 1) * dc];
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

        let mut q = h[..qk_dim].to_vec();
        let mut k = h[qk_dim..2 * qk_dim].to_vec();
        for head in 0..hk {
            cpu::l2_norm_row(&mut q[head * s_dim..(head + 1) * s_dim], cfg.rms_eps);
            cpu::l2_norm_row(&mut k[head * s_dim..(head + 1) * s_dim], cfg.rms_eps);
        }
        let q_scale = 1.0f32 / (s_dim as f32).sqrt();
        for v in q.iter_mut() {
            *v *= q_scale;
        }
        let v = &h[2 * qk_dim..2 * qk_dim + v_dim];

        let mut gate = vec![0f32; hv];
        let mut beta = vec![0f32; hv];
        for i in 0..hv {
            gate[i] = hw.ssm_a[i] * softplus(alpha[i] + hw.dt[i]);
            beta[i] = sigmoid(beta_raw[i]);
        }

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
            out_h.fill(0.0);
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

        let mut y = vec![0f32; v_dim];
        for head in 0..hv {
            let o_row = &o[head * s_dim..(head + 1) * s_dim];
            let ss: f64 = o_row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = (1.0 / (ss / s_dim as f64 + cfg.rms_eps as f64).sqrt()) as f32;
            for j in 0..s_dim {
                let zz = sigmoid(z[head * s_dim + j]);
                y[head * s_dim + j] = round_bf16(o_row[j] * inv * hw.ssm_norm[j] * zz);
            }
        }
        let mut out = self.gemv1(&y, &out_w)?;
        round_bf16_inplace(&mut out);
        Ok(out)
    }

    // ------------------------------------------------------------------ QSA

    fn qsa_layer(&self, layer: usize, st: &mut QsaLayer, x: &[f32], pos: usize) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let n_rot = cfg.n_rot;
        let ikh = cfg.idx_heads;
        let idim = cfg.idx_dim;
        let rblock = cfg.idx_block;
        let n_kv = pos + 1;

        let (q_w, k_w, v_w, o_w, iq_w, ik_w) = match self.layers[layer].attn {
            AttnW::Qsa { q, k, v, o, iq, ik } => (q, k, v, o, iq, ik),
            _ => return Err(format!("qsa_layer called on recurrent layer {layer}")),
        };
        let hw = self.hosts[layer].qsa.as_ref().ok_or_else(|| format!("L{layer}: missing QSA host weights"))?;
        let outs = self.gemv_batch(x, &[q_w, k_w, v_w, iq_w, ik_w])?;
        let q_full = &outs[0];
        let mut kcur = outs[1].clone();
        let vcur = outs[2].clone();
        let mut q_idx = outs[3].clone();
        let raw = outs[4].clone();
        if q_full.len() != nh * 2 * hd {
            return Err(format!("qsa L{layer}: attn_q returned {}", q_full.len()));
        }
        if kcur.len() != nkv * hd || vcur.len() != nkv * hd {
            return Err(format!("qsa L{layer}: k/v shape {} {}", kcur.len(), vcur.len()));
        }
        if raw.len() != idim || q_idx.len() != ikh * idim {
            return Err(format!("qsa L{layer}: indexer shape {} {}", raw.len(), q_idx.len()));
        }

        for h in 0..nkv {
            let row = &mut kcur[h * hd..(h + 1) * hd];
            cpu::rmsnorm_weighted(row, &hw.k_norm, cfg.rms_eps);
            cpu::rope_neox(row, n_rot, pos, cfg.rope_theta);
        }
        let mut qn_vec = vec![0f32; nh * hd];
        for h in 0..nh {
            let src = &q_full[h * 2 * hd..h * 2 * hd + hd];
            let dst = &mut qn_vec[h * hd..(h + 1) * hd];
            dst.copy_from_slice(src);
            cpu::rmsnorm_weighted(dst, &hw.q_norm, cfg.rms_eps);
            cpu::rope_neox(dst, n_rot, pos, cfg.rope_theta);
        }
        for h in 0..ikh {
            let row = &mut q_idx[h * idim..(h + 1) * idim];
            cpu::rmsnorm_weighted(row, &hw.iq_norm, cfg.rms_eps);
            cpu::rope_neox(row, n_rot, pos, cfg.rope_theta);
        }

        st.k.extend_from_slice(&kcur);
        st.v.extend_from_slice(&vcur);
        st.raw.extend_from_slice(&raw);
        let n_bid = n_kv / rblock;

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
            cpu::rmsnorm_weighted(&mut m, &hw.ik_norm, cfg.rms_eps);
            cpu::rope_neox(&mut m, n_rot, (b * rblock) as usize, cfg.rope_theta);
            pooled[b * idim..(b + 1) * idim].copy_from_slice(&m);
        }
        let mut dead = st.raw[0..idim].to_vec();
        cpu::rmsnorm_weighted(&mut dead, &hw.ik_norm, cfg.rms_eps);
        cpu::rope_neox(&mut dead, n_rot, 0, cfg.rope_theta);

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
        let mut out = self.gemv1(&attn, &o_w)?;
        round_bf16_inplace(&mut out);
        Ok(out)
    }

    // ------------------------------------------------------------------ MoE

    /// Resolve the selected experts for `layer` in the VRAM expert cache.
    /// Returns the device base address of each expert record (layout
    /// `[gate | up | down]`). Misses are copied from the mmap'd GGUF into the
    /// pinned staging buffer in parallel and enqueued as H2D copies; callers
    /// must have a barrier before launching kernels that read them.
    fn resolve_experts(&self, layer: usize, sel: &[usize]) -> Result<Vec<u64>, String> {
        let info = &self.expert_info[layer];
        let g = &self.model.g;
        let gate = Weight::new(g, &info.gate_name)?;
        let up = Weight::new(g, &info.up_name)?;
        let down = Weight::new(g, &info.down_name)?;
        if gate.row_bytes() * info.ff != info.gate_bytes
            || up.row_bytes() * info.ff != info.up_bytes
            || down.row_bytes() * info.hidden != info.down_bytes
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
            } else {
                self.cache_misses.set(self.cache_misses.get() + 1);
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
                copies.push((dst, gate.rows_bytes(e * info.ff, info.ff)));
                copies.push((dst + info.gate_bytes, up.rows_bytes(e * info.ff, info.ff)));
                copies.push((dst + info.gate_bytes + info.up_bytes, down.rows_bytes(e * info.hidden, info.hidden)));
            }
            use rayon::prelude::*;
            copies.par_iter().for_each(|(off, src)| unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr as *mut u8).add(*off), src.len());
            });
            for (mi, &(slot, _)) in misses.iter().enumerate() {
                self.be
                    .copy_h2d_async(
                        self.dev_cache + (slot * sb) as u64,
                        (base_addr + mi * sb) as *const u8,
                        sb,
                    )
                    .map_err(|e| format!("stage experts L{layer}: {e}"))?;
            }
        }
        Ok(bases)
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.cache_hits.get(), self.cache_misses.get())
    }

    fn moe_layer(&self, layer: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let n = cfg.hidden_size;
        let ff = cfg.moe_intermediate_size;
        let topk = cfg.n_expert_used;
        let mw = &self.layers[layer].moe;
        let host = &self.hosts[layer];

        let dbg = std::env::var("HAOMANA_MOE_TRACE").is_ok();
        let tt = Instant::now();
        // router + shared expert gate/up in one batch
        let outs = self.gemv_batch(x, &[mw.router, mw.gate, mw.up])?;
        let t_b1 = tt.elapsed().as_secs_f64();
        let mut logits = outs[0].clone();
        if logits.len() != cfg.n_expert {
            return Err(format!("moe L{layer}: router {} != {}", logits.len(), cfg.n_expert));
        }
        cpu::softmax_inplace(&mut logits);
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

        let sg = &outs[1];
        let su = &outs[2];
        if sg.len() != ff || su.len() != ff {
            return Err(format!("moe L{layer}: shared gate/up {} {}", sg.len(), su.len()));
        }
        let mut gil = host.shexp_gate_in.clone();
        round_bf16_inplace(&mut gil);
        let g_gate = sigmoid(dot(x, &gil));
        let mut act = vec![0f32; ff];
        for i in 0..ff {
            act[i] = round_bf16(silu(sg[i]) * su[i]);
        }
        let tt = Instant::now();
        let t_sd = tt.elapsed().as_secs_f64();

        // routed experts: resolve cache slots (staging misses), then gate/up batch
        let info = &self.expert_info[layer];
        let tt = Instant::now();
        let bases = self.resolve_experts(layer, sel)?;
        let t_st = tt.elapsed().as_secs_f64();
        let mut tasks = Vec::with_capacity(2 * topk);
        for i in 0..topk {
            tasks.push(Task {
                w_ptr: bases[i],
                ty: info.gate_ty,
                n: info.ff,
                k: info.hidden,
                x_off: 0,
                y_off: i * info.ff,
            });
            tasks.push(Task {
                w_ptr: bases[i] + (info.gate_bytes as u64),
                ty: info.up_ty,
                n: info.ff,
                k: info.hidden,
                x_off: 0,
                y_off: (topk + i) * info.ff,
            });
        }
        let tt = Instant::now();
        let gu = self.run_tasks(x, &tasks, 2 * topk * info.ff)?;
        let t_gu = tt.elapsed().as_secs_f64();
        let mut acts = vec![0f32; topk * info.ff];
        for i in 0..topk {
            let g = &gu[i * info.ff..(i + 1) * info.ff];
            let u = &gu[(topk + i) * info.ff..(topk + i + 1) * info.ff];
            for j in 0..info.ff {
                acts[i * info.ff + j] = round_bf16(silu(g[j]) * u[j]);
            }
        }
        // One down batch for the routed experts plus the shared expert: the shared
        // activation is appended as an extra input slice and its output lands after
        // the routed outputs.
        let mut acts_all = acts;
        acts_all.extend_from_slice(&act);
        let mut dtasks = Vec::with_capacity(topk + 1);
        for i in 0..topk {
            dtasks.push(Task {
                w_ptr: bases[i] + ((info.gate_bytes + info.up_bytes) as u64),
                ty: info.down_ty,
                n: info.hidden,
                k: info.ff,
                x_off: i * info.ff,
                y_off: i * info.hidden,
            });
        }
        dtasks.push(Task {
            w_ptr: mw.down.ptr,
            ty: mw.down.ty,
            n: info.hidden,
            k: info.ff,
            x_off: topk * info.ff,
            y_off: topk * info.hidden,
        });
        let tt = Instant::now();
        let ds = self.run_tasks(&acts_all, &dtasks, (topk + 1) * info.hidden)?;
        let t_dn = tt.elapsed().as_secs_f64();
        let mut y = vec![0f32; n];
        for j in 0..n {
            y[j] = ds[topk * info.hidden + j] * g_gate;
        }
        for i in 0..topk {
            let d = &ds[i * info.hidden..(i + 1) * info.hidden];
            let w = weights[i];
            for j in 0..n {
                y[j] += w * d[j];
            }
        }
        round_bf16_inplace(&mut y);
        if dbg && layer < 3 {
            eprintln!(
                "[moe L{layer}] b1={:.3}ms sdown={:.3}ms stage={:.3}ms gu={:.3}ms down={:.3}ms",
                t_b1 * 1e3, t_sd * 1e3, t_st * 1e3, t_gu * 1e3, t_dn * 1e3
            );
        }
        Ok(y)
    }

    // ------------------------------------------------------------- forward

    pub fn forward_token(&self, s: &mut Session, token: i32) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let pos = s.pos;
        let n = cfg.hidden_size;

        let emb_w = Weight::new(&self.model.g, "token_embd.weight")?;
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
        let (mut t_ple, mut t_gr, mut t_gdn, mut t_qsa, mut t_moe, mut t_head) =
            (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);

        let mut gi = 0usize;
        let mut qi = 0usize;
        for layer in 0..cfg.n_layer {
            if cfg.ple_layer == Some(layer) {
                let t = Instant::now();
                self.ple_update(s, &mut r, pos)?;
                t_ple += t.elapsed().as_secs_f64();
            }
            let t = Instant::now();
            let (mixed, inject) = self.gr_read(layer, false, &r, true)?;
            let block_out = if cfg.recurrent_layers[layer] {
                t_gr += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let out = self.gdn_layer(layer, &mut s.gdn[gi], &mixed)?;
                t_gdn += t.elapsed().as_secs_f64();
                gi += 1;
                out
            } else {
                t_gr += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let out = self.qsa_layer(layer, &mut s.qsa[qi], &mixed, pos)?;
                t_qsa += t.elapsed().as_secs_f64();
                qi += 1;
                out
            };
            cpu::gr_write(&mut r, &block_out, &inject, cfg);

            let t = Instant::now();
            let (mixed2, inject2) = self.gr_read(layer, true, &r, true)?;
            t_gr += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let block_out2 = self.moe_layer(layer, &mixed2)?;
            t_moe += t.elapsed().as_secs_f64();
            cpu::gr_write(&mut r, &block_out2, &inject2, cfg);
            if trace {
                let norm: f64 = r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                eprintln!(
                    "[trace-gpu] L{layer} attn0={:.6} ffn0={:.6} r0={:.6} r1={:.6} |r|={:.4}",
                    block_out[0], block_out2[0], r[0], r[1], norm
                );
            }
        }
        let t = Instant::now();
        let mixed_final = self.gr_read_output(&r)?;
        let mut mf = mixed_final;
        round_bf16_inplace(&mut mf);
        let logits = self.gemv1(&mf, &self.head)?;
        t_head += t.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "[gpu-prof] pos={pos} ple={:.3} gr={:.3} gdn={:.3} qsa={:.3} moe={:.3} head={:.3} total={:.3}",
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
