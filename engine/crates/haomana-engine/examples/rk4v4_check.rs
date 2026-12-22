//! GPU check for the rk4v4 4-bit KV kernels: `hm_qsa_kv_quant_rk4`,
//! `hm_qsa_q_rot_rk4` and `hm_qsa_attn_v2_rk4` vs the CPU reference in
//! `haomana_engine::rk4v4`.
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn f16_bits_match(h: u16, v: f32) -> bool {
    v == f16_bits_to_f32(h) || (v.to_bits() & 0x7fff_ffff) < 1 && (h & 0x7fff) == 0
}

fn main() {
    let be = L0Backend::new().unwrap();
    let nh = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let group = nh / nkv;
    let cells = 64usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let lstride = cells;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.8
    };
    // Per-cell raw K/V projections [cells][nkv][hd] plus outliers.
    let mut kf = vec![0f32; cells * nkv * hd];
    let mut vf = vec![0f32; cells * nkv * hd];
    for i in 0..kf.len() {
        kf[i] = rnd();
        vf[i] = rnd();
    }
    for t in 0..cells {
        kf[(t * nkv) * hd + 5] = 3.5; // outlier like real post-RoPE keys
    }
    // q_full: [nh][2*hd] with query in the first half and gate in the second.
    let mut q_full = vec![0f32; nh * 2 * hd];
    for i in 0..q_full.len() {
        q_full[i] = rnd();
    }

    // ---------------- CPU reference ----------------
    let mut kq = vec![0u8; cells * nkv * 128];
    let mut ks = vec![0f32; cells * nkv * 4];
    let mut vq = vec![0u8; cells * nkv * 128];
    let mut vs = vec![0f32; cells * nkv * 8];
    let mut kdec = vec![0f32; cells * nkv * hd];
    let mut vdec = vec![0f32; cells * nkv * hd];
    for t in 0..cells {
        for kv in 0..nkv {
            let base = (t * nkv + kv) * hd;
            let krow: [f32; 256] = kf[base..base + hd].try_into().unwrap();
            let vrow: [f32; 256] = vf[base..base + hd].try_into().unwrap();
            let mut c = [0u8; 128];
            let mut s = [0f32; 4];
            haomana_engine::rk4v4::encode_k_row(&krow, &mut c, &mut s);
            kq[(t * nkv + kv) * 128..(t * nkv + kv + 1) * 128].copy_from_slice(&c);
            ks[(t * nkv + kv) * 4..(t * nkv + kv + 1) * 4].copy_from_slice(&s);
            kdec[base..base + hd].copy_from_slice(&haomana_engine::rk4v4::decode_k_row(&c, &s));
            let mut vc = [0u8; 128];
            let mut vsc = [0f32; 8];
            haomana_engine::rk4v4::encode_v_row(&vrow, &mut vc, &mut vsc);
            vq[(t * nkv + kv) * 128..(t * nkv + kv + 1) * 128].copy_from_slice(&vc);
            vs[(t * nkv + kv) * 8..(t * nkv + kv + 1) * 8].copy_from_slice(&vsc);
            vdec[base..base + hd].copy_from_slice(&haomana_engine::rk4v4::decode_v_row(&vc, &vsc));
        }
    }
    let mut rq = vec![0f32; nh * hd];
    for h in 0..nh {
        let mut row = [0f32; 256];
        row.copy_from_slice(&q_full[h * 2 * hd..h * 2 * hd + hd]);
        haomana_engine::rk4v4::hadamard256(&mut row);
        rq[h * hd..(h + 1) * hd].copy_from_slice(&row);
    }
    let mut cpu_attn = vec![0f32; nh * hd];
    for h in 0..nh {
        let kv = h / group;
        let mut sc = vec![0f32; cells];
        let mut mx = f32::MIN;
        for t in 0..cells {
            let base = (t * nkv + kv) * hd;
            let mut acc = 0f32;
            for d in 0..hd {
                acc += rq[h * hd + d] * kdec[base + d];
            }
            sc[t] = acc * scale;
            if sc[t] > mx {
                mx = sc[t];
            }
        }
        let mut sum = 0f32;
        for t in 0..cells {
            sc[t] = (sc[t] - mx).exp();
            sum += sc[t];
        }
        for d in 0..hd {
            let mut acc = 0f32;
            for t in 0..cells {
                let base = (t * nkv + kv) * hd;
                acc += (sc[t] / sum) * vdec[base + d];
            }
            let gate = q_full[h * 2 * hd + hd + d];
            let sig = 1.0f32 / (1.0f32 + (-gate).exp());
            cpu_attn[h * hd + d] = round_bf16(acc * sig);
        }
    }

    // ---------------- GPU ----------------
    let d_kf = be.alloc_device(kf.len() * 4).unwrap();
    let d_vf = be.alloc_device(vf.len() * 4).unwrap();
    let d_qf = be.alloc_device(q_full.len() * 4).unwrap();
    be.copy_h2d(d_kf, kf.as_ptr() as *const u8, kf.len() * 4).unwrap();
    be.copy_h2d(d_vf, vf.as_ptr() as *const u8, vf.len() * 4).unwrap();
    be.copy_h2d(d_qf, q_full.as_ptr() as *const u8, q_full.len() * 4).unwrap();
    let d_kq = be.alloc_device(cells * nkv * 128).unwrap();
    let d_ks = be.alloc_device(cells * nkv * 4 * 2).unwrap();
    let d_vq = be.alloc_device(cells * nkv * 128).unwrap();
    let d_vs = be.alloc_device(cells * nkv * 8 * 2).unwrap();
    let d_qrot = be.alloc_device(nh * hd * 4).unwrap();
    let d_attn = be.alloc_device(nh * hd * 4).unwrap();
    let d_logits = be.alloc_device(nh * lstride * 4).unwrap();
    let d_ids = be.alloc_device(cells * 4).unwrap();

    for t in 0..cells {
        be.launch_wg(
            "hm_qsa_kv_quant_rk4",
            &[
                KernelArg::Ptr(d_kf + (t * nkv * hd * 4) as u64),
                KernelArg::Ptr(d_vf + (t * nkv * hd * 4) as u64),
                KernelArg::Ptr(d_kq),
                KernelArg::Ptr(d_ks),
                KernelArg::Ptr(d_vq),
                KernelArg::Ptr(d_vs),
                KernelArg::U32(nkv as u32),
                KernelArg::U32(hd as u32),
                KernelArg::U32(t as u32),
            ],
            [nkv as u32, 1, 1],
            256,
        )
        .unwrap();
    }
    be.launch_wg(
        "hm_qsa_q_rot_rk4",
        &[
            KernelArg::Ptr(d_qf),
            KernelArg::Ptr(d_qrot),
            KernelArg::U32(nh as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32((2 * hd) as u32),
        ],
        [nh as u32, 1, 1],
        256,
    )
    .unwrap();
    be.launch_wg(
        "hm_qsa_attn_v2_rk4",
        &[
            KernelArg::Ptr(d_attn),
            KernelArg::Ptr(d_logits),
            KernelArg::Ptr(d_qrot),
            KernelArg::Ptr(d_qf),
            KernelArg::Ptr(d_kq),
            KernelArg::Ptr(d_ks),
            KernelArg::Ptr(d_vq),
            KernelArg::Ptr(d_vs),
            KernelArg::Ptr(d_ids),
            KernelArg::U32(0),
            KernelArg::U32(cells as u32),
            KernelArg::U32(cells as u32),
            KernelArg::U32(nkv as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32(group as u32),
            KernelArg::U32(lstride as u32),
            KernelArg::F32(scale),
        ],
        [nh as u32, 1, 1],
        256,
    )
    .unwrap();
    be.synchronize().unwrap();

    let mut hb = vec![0u8; cells * nkv * 128];
    be.copy_d2h(hb.as_mut_ptr(), d_kq, hb.len()).unwrap();
    let kq_mismatch = hb.iter().zip(kq.iter()).filter(|(a, b)| a != b).count();
    let mut hb2 = vec![0u8; cells * nkv * 4 * 2];
    be.copy_d2h(hb2.as_mut_ptr(), d_ks, hb2.len()).unwrap();
    let ks_mismatch = hb2
        .chunks(2)
        .zip(ks.iter())
        .filter(|(a, b)| !f16_bits_match(u16::from_le_bytes([a[0], a[1]]), **b))
        .count();
    let mut hb3 = vec![0u8; cells * nkv * 128];
    be.copy_d2h(hb3.as_mut_ptr(), d_vq, hb3.len()).unwrap();
    let vq_mismatch = hb3.iter().zip(vq.iter()).filter(|(a, b)| a != b).count();
    let mut hb4 = vec![0u8; cells * nkv * 8 * 2];
    be.copy_d2h(hb4.as_mut_ptr(), d_vs, hb4.len()).unwrap();
    let vs_mismatch = hb4
        .chunks(2)
        .zip(vs.iter())
        .filter(|(a, b)| !f16_bits_match(u16::from_le_bytes([a[0], a[1]]), **b))
        .count();

    let mut attn = vec![0f32; nh * hd];
    let mut hab = vec![0u8; nh * hd * 4];
    be.copy_d2h(hab.as_mut_ptr(), d_attn, hab.len()).unwrap();
    for i in 0..nh * hd {
        attn[i] = f32::from_le_bytes([hab[4 * i], hab[4 * i + 1], hab[4 * i + 2], hab[4 * i + 3]]);
    }
    let mut mx = 0f32;
    let mut l2 = 0f32;
    let mut ref_l2 = 0f32;
    for i in 0..nh * hd {
        let d = (attn[i] - cpu_attn[i]).abs();
        if d > mx {
            mx = d;
        }
        l2 += (attn[i] - cpu_attn[i]).powi(2);
        ref_l2 += cpu_attn[i].powi(2);
    }
    let rel = (l2 / ref_l2.max(1e-20)).sqrt();
    println!("[rk4v4] code mismatches k_q={kq_mismatch} v_q={vq_mismatch}");
    println!("[rk4v4] scale mismatches k_s={ks_mismatch} v_s={vs_mismatch}");
    println!("[rk4v4] attn gpu-vs-cpu max_abs={mx:.3e} rel_l2={rel:.3e}");
    // Compare against an f32 attention over the unquantized K/V as a quality indicator.
    let mut qraw = vec![0f32; nh * hd];
    for h in 0..nh {
        qraw[h * hd..(h + 1) * hd].copy_from_slice(&q_full[h * 2 * hd..h * 2 * hd + hd]);
    }
    let mut raw_l2 = 0f32;
    let mut ql2 = 0f32;
    for h in 0..nh {
        let kv = h / group;
        let mut sc = vec![0f32; cells];
        let mut mxr = f32::MIN;
        for t in 0..cells {
            let base = (t * nkv + kv) * hd;
            let mut acc = 0f32;
            for d in 0..hd {
                acc += qraw[h * hd + d] * kf[base + d];
            }
            sc[t] = acc * scale;
            if sc[t] > mxr {
                mxr = sc[t];
            }
        }
        let mut sum = 0f32;
        for t in 0..cells {
            sc[t] = (sc[t] - mxr).exp();
            sum += sc[t];
        }
        for d in 0..hd {
            let mut acc = 0f32;
            for t in 0..cells {
                let base = (t * nkv + kv) * hd;
                acc += (sc[t] / sum) * vf[base + d];
            }
            let gate = q_full[h * 2 * hd + hd + d];
            let sig = 1.0f32 / (1.0f32 + (-gate).exp());
            let raw = round_bf16(acc * sig);
            raw_l2 += raw * raw;
            ql2 += (attn[h * hd + d] - raw) * (attn[h * hd + d] - raw);
        }
    }
    println!(
        "[rk4v4] gpu-vs-f32 rel_l2={:.3e}",
        (ql2 / raw_l2.max(1e-20)).sqrt()
    );
    let mut zero = 0usize;
    for i in 0..attn.len() {
        if !attn[i].is_finite() || attn[i] == 0.0 {
            zero += 1;
        }
    }
    println!("[rk4v4] nonfinite/zero count={zero}/{}", attn.len());
}
