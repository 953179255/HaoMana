//! 临时数值检查：hm_qsa_attn（旧 64 线程版）vs hm_qsa_attn_v2（256 线程块并行）vs CPU 参考。
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let be = L0Backend::new().unwrap();
    let nh = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let group = nh / nkv;
    let max_ctx = 400usize;
    let n_sel = 80usize;
    let lstride = max_ctx;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
    };
    let qn: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
    let q_full: Vec<f32> = (0..nh * 2 * hd).map(|_| rnd()).collect();
    let k_cache: Vec<f32> = (0..max_ctx * nkv * hd).map(|_| rnd()).collect();
    let v_cache: Vec<f32> = (0..max_ctx * nkv * hd).map(|_| rnd()).collect();
    let ids: Vec<u32> = (0..n_sel).map(|i| i as u32).collect();

    // CPU reference (contiguous ids)
    let mut cpu = vec![0f32; nh * hd];
    let ctx_stride = nkv * hd;
    for h in 0..nh {
        let kv = h / group;
        let mut sc = vec![0f32; n_sel];
        let mut mx = f32::MIN;
        for t in 0..n_sel {
            let mut s = 0f32;
            for d in 0..hd {
                s += qn[h * hd + d] * k_cache[t * ctx_stride + kv * hd + d];
            }
            s *= scale;
            sc[t] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0f32;
        for t in 0..n_sel {
            sc[t] = (sc[t] - mx).exp();
            sum += sc[t];
        }
        for d in 0..hd {
            let mut acc = 0f32;
            for t in 0..n_sel {
                acc += (sc[t] / sum) * v_cache[t * ctx_stride + kv * hd + d];
            }
            let gate = q_full[h * 2 * hd + hd + d];
            let sig = 1.0f32 / (1.0f32 + (-gate).exp());
            let v = acc * sig;
            // round to bf16 like the kernel
            let bits = v.to_bits();
            let rb = f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000);
            cpu[h * hd + d] = rb;
        }
    }

    let d_qn = be.alloc_device(qn.len() * 4).unwrap();
    let d_qf = be.alloc_device(q_full.len() * 4).unwrap();
    let d_k = be.alloc_device(k_cache.len() * 4).unwrap();
    let d_v = be.alloc_device(v_cache.len() * 4).unwrap();
    let d_ids = be.alloc_device(ids.len() * 4).unwrap();
    let d_attn = be.alloc_device(nh * hd * 4).unwrap();
    let d_logits = be.alloc_device(nh * lstride * 4).unwrap();
    let d_attn2 = be.alloc_device(nh * hd * 4).unwrap();
    let d_logits2 = be.alloc_device(nh * lstride * 4).unwrap();
    be.copy_h2d(d_qn, qn.as_ptr() as *const u8, qn.len() * 4).unwrap();
    be.copy_h2d(d_qf, q_full.as_ptr() as *const u8, q_full.len() * 4).unwrap();
    be.copy_h2d(d_k, k_cache.as_ptr() as *const u8, k_cache.len() * 4).unwrap();
    be.copy_h2d(d_v, v_cache.as_ptr() as *const u8, v_cache.len() * 4).unwrap();
    be.copy_h2d(d_ids, ids.as_ptr() as *const u8, ids.len() * 4).unwrap();

    let args = |attn: u64, logits: u64| {
        vec![
            KernelArg::Ptr(attn),
            KernelArg::Ptr(logits),
            KernelArg::Ptr(d_qn),
            KernelArg::Ptr(d_qf),
            KernelArg::Ptr(d_k),
            KernelArg::Ptr(d_v),
            KernelArg::Ptr(d_ids),
            KernelArg::U32(0),
            KernelArg::U32(n_sel as u32),
            KernelArg::U32(n_sel as u32),
            KernelArg::U32(nkv as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32(group as u32),
            KernelArg::U32(lstride as u32),
            KernelArg::F32(scale),
        ]
    };
    be.launch("hm_qsa_attn", &args(d_attn, d_logits), [nh as u32, 1, 1]).unwrap();
    be.launch_wg("hm_qsa_attn_v2", &args(d_attn2, d_logits2), [nh as u32, 1, 1], 256).unwrap();
    be.synchronize().unwrap();
    let mut old = vec![0f32; nh * hd];
    let mut new = vec![0f32; nh * hd];
    let mut hbuf = vec![0u8; nh * hd * 4];
    be.copy_d2h(hbuf.as_mut_ptr(), d_attn, hbuf.len()).unwrap();
    for i in 0..nh * hd {
        old[i] = f32::from_le_bytes([hbuf[4 * i], hbuf[4 * i + 1], hbuf[4 * i + 2], hbuf[4 * i + 3]]);
    }
    be.copy_d2h(hbuf.as_mut_ptr(), d_attn2, hbuf.len()).unwrap();
    for i in 0..nh * hd {
        new[i] = f32::from_le_bytes([hbuf[4 * i], hbuf[4 * i + 1], hbuf[4 * i + 2], hbuf[4 * i + 3]]);
    }
    let err = |a: &[f32], b: &[f32]| -> (f32, f32) {
        let mx = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let l2: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
        let ref_l2: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
        (mx, l2 / ref_l2.max(1e-20))
    };
    let (mo, ro) = err(&old, &cpu);
    let (mn, rn) = err(&new, &cpu);
    let (m2, r2) = err(&new, &old);
    println!("[qsa] old-vs-cpu max_abs={mo:.3e} rel_l2={ro:.3e}");
    println!("[qsa] new-vs-cpu max_abs={mn:.3e} rel_l2={rn:.3e}");
    println!("[qsa] new-vs-old max_abs={m2:.3e} rel_l2={r2:.3e}");
    println!("[qsa] first old={} new={} cpu={}", old[0], new[0], cpu[0]);
    let mut bad = 0usize;
    for i in 0..old.len() {
        if !old[i].is_finite() || old[i] == 0.0 {
            bad += 1;
        }
    }
    println!("[qsa] nonfinite/zero old count={bad}/{}", old.len());

    // Batched all-cells attention kernel (hm_qsa_attn_v2_mt): m=5 tokens at
    // consecutive positions pos0..pos0+4 with stride-separated per-token ws.
    // pos0=300 covers two 256-key online-softmax blocks (rescale path) and the
    // per-warp V accumulation / local-memory combine.
    {
        let m = 5usize;
        let pos0 = 300usize;
        let stride = nh * 2 * hd; // >= per-token qn / qfull / attn sizes
        let mut qn_m = vec![0f32; m * stride];
        let mut qf_m = vec![0f32; m * stride];
        for b in 0..m {
            for h in 0..nh {
                for d in 0..hd {
                    qn_m[b * stride + h * hd + d] = rnd();
                }
            }
            for i in 0..nh * 2 * hd {
                qf_m[b * stride + i] = rnd();
            }
        }
        let d_qn_m = be.alloc_device(m * stride * 4).unwrap();
        let d_qf_m = be.alloc_device(m * stride * 4).unwrap();
        let d_attn_m = be.alloc_device(m * stride * 4).unwrap();
        be.copy_h2d(d_qn_m, qn_m.as_ptr() as *const u8, m * stride * 4).unwrap();
        be.copy_h2d(d_qf_m, qf_m.as_ptr() as *const u8, m * stride * 4).unwrap();
        be.launch_wg(
            "hm_qsa_attn_v2_mt",
            &[
                KernelArg::Ptr(d_attn_m),
                KernelArg::Ptr(d_qn_m),
                KernelArg::Ptr(d_qf_m),
                KernelArg::Ptr(d_k),
                KernelArg::Ptr(d_v),
                KernelArg::U32(pos0 as u32),
                KernelArg::U32(nkv as u32),
                KernelArg::U32(hd as u32),
                KernelArg::U32(group as u32),
                KernelArg::F32(scale),
                KernelArg::U32(stride as u32),
            ],
            [nh as u32, m as u32, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0f32; m * stride];
        let mut hb = vec![0u8; m * stride * 4];
        be.copy_d2h(hb.as_mut_ptr(), d_attn_m, hb.len()).unwrap();
        for i in 0..m * stride {
            got[i] = f32::from_le_bytes([hb[4 * i], hb[4 * i + 1], hb[4 * i + 2], hb[4 * i + 3]]);
        }
        let mut worst = 0f32;
        let mut worst_rel = 0f32;
        for b in 0..m {
            let n_kv = pos0 + b + 1;
            let mut refv = vec![0f32; nh * hd];
            for h in 0..nh {
                let kv = h / group;
                let mut sc = vec![0f32; n_kv];
                let mut mx = f32::MIN;
                for t in 0..n_kv {
                    let mut sacc = 0f32;
                    for d in 0..hd {
                        sacc += qn_m[b * stride + h * hd + d] * k_cache[t * ctx_stride + kv * hd + d];
                    }
                    sc[t] = sacc * scale;
                    if sc[t] > mx {
                        mx = sc[t];
                    }
                }
                let mut sum = 0f32;
                for t in 0..n_kv {
                    sc[t] = (sc[t] - mx).exp();
                    sum += sc[t];
                }
                for d in 0..hd {
                    let mut acc = 0f32;
                    for t in 0..n_kv {
                        acc += (sc[t] / sum) * v_cache[t * ctx_stride + kv * hd + d];
                    }
                    let gate = qf_m[b * stride + h * 2 * hd + hd + d];
                    let sig = 1.0f32 / (1.0f32 + (-gate).exp());
                    let v = acc * sig;
                    let bits = v.to_bits();
                    let rb = f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000);
                    refv[h * hd + d] = rb;
                }
            }
            for i in 0..nh * hd {
                let gv = got[b * stride + i];
                let d = (gv - refv[i]).abs();
                if d > worst {
                    worst = d;
                }
                let denom = refv[i].abs().max(1e-3);
                let r = d / denom;
                if r > worst_rel {
                    worst_rel = r;
                }
            }
        }
        println!("[qsa-mt] m={m} pos0={pos0} vs-cpu max_abs={worst:.3e} max_rel={worst_rel:.3e}");
    }
}
