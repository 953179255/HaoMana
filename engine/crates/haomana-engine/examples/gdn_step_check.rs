//! Check of the three-launch GDN recurrence (`hm_gdn_qk_norm_mt` +
//! `hm_gdn_step5_mt` + `hm_gdn_out_norm_mt`) against `hm_gdn_step3_mt`
//! (bitwise) and an f64 CPU reference (error report) on random data.
//!
//! Usage: `gdn_step_check [tokens] [seed]`
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    let r = b + 0x7fff + ((b >> 16) & 1);
    f32::from_bits(r & 0xffff_0000)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let m: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let seed: u64 = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(0x9e37_79b9_7f4a_7c15);
    let (s_dim, hk, hv) = (128usize, 16usize, 32usize);
    let qk = hk * s_dim;
    let stride = 3 * qk + hv * s_dim;
    let eps = 1e-6f32;
    let q_scale = 1.0 / (s_dim as f32).sqrt();
    let n = m * stride;
    let mut seed = seed;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };
    let mut uni = move |lo: f32, hi: f32| lo + (hi - lo) * (rnd() as f32 / 4294967296.0);
    let h: Vec<f32> = (0..n).map(|_| uni(-1.5, 1.5)).collect();
    let dec: Vec<f32> = (0..n)
        .map(|i| if i % stride < hv { uni(0.5, 1.0) } else { 0.0 })
        .collect();
    let beta: Vec<f32> = (0..n)
        .map(|i| if i % stride < hv { uni(0.05, 1.0) } else { 0.0 })
        .collect();
    let z: Vec<f32> = (0..n).map(|_| uni(-2.0, 2.0)).collect();
    let norm: Vec<f32> = (0..s_dim).map(|_| uni(0.5, 1.5)).collect();
    let state0: Vec<f32> = (0..hv * 128 * 128).map(|_| uni(-0.5, 0.5)).collect();

    let bytes = n * 4;
    let sb = state0.len() * 4;
    let alloc = |v: &[f32]| {
        let d = be.alloc_device(v.len() * 4).unwrap();
        be.copy_h2d(d, v.as_ptr() as *const u8, v.len() * 4).unwrap();
        d
    };
    let d_h3 = alloc(&h);
    let d_h5 = alloc(&h);
    let d_dec = alloc(&dec);
    let d_beta = alloc(&beta);
    let d_z = alloc(&z);
    let d_norm = alloc(&norm);
    let d_y3 = be.alloc_device(bytes).unwrap();
    let d_y5 = be.alloc_device(bytes).unwrap();
    let d_s3 = alloc(&state0);
    let d_s5 = alloc(&state0);
    let u32 = |v: usize| KernelArg::U32(v as u32);
    let t = std::time::Instant::now();
    be.launch_wg(
        "hm_gdn_step3_mt",
        &[
            KernelArg::Ptr(d_y3),
            KernelArg::Ptr(d_s3),
            KernelArg::Ptr(d_h3),
            KernelArg::Ptr(d_dec),
            KernelArg::Ptr(d_beta),
            KernelArg::Ptr(d_z),
            KernelArg::Ptr(d_norm),
            KernelArg::F32(eps),
            u32(s_dim),
            u32(hk),
            u32(hv),
            KernelArg::F32(q_scale),
            u32(m),
            u32(stride),
        ],
        [hv as u32, 1, 1],
        512,
    )
    .unwrap();
    be.synchronize().unwrap();
    let t3 = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    be.launch_wg(
        "hm_gdn_qk_norm_mt",
        &[
            KernelArg::Ptr(d_h5),
            KernelArg::F32(eps),
            u32(qk),
            u32(hk),
            KernelArg::F32(q_scale),
            u32(m),
            u32(stride),
        ],
        [m as u32, 1, 1],
        16 * hk as u32,
    )
    .unwrap();
    be.synchronize().unwrap();
    let tp = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    be.launch_wg(
        "hm_gdn_step5_mt",
        &[
            KernelArg::Ptr(d_y5),
            KernelArg::Ptr(d_s5),
            KernelArg::Ptr(d_h5),
            KernelArg::Ptr(d_dec),
            KernelArg::Ptr(d_beta),
            u32(s_dim),
            u32(hk),
            u32(hv),
            u32(m),
            u32(stride),
        ],
        [hv as u32, 1, 1],
        512,
    )
    .unwrap();
    be.synchronize().unwrap();
    let tr = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    be.launch_wg(
        "hm_gdn_out_norm_mt",
        &[
            KernelArg::Ptr(d_y5),
            KernelArg::Ptr(d_z),
            KernelArg::Ptr(d_norm),
            KernelArg::F32(eps),
            u32(s_dim),
            u32(hv),
            u32(m),
            u32(stride),
        ],
        [m as u32, (hv / 32).max(1) as u32, 1],
        256,
    )
    .unwrap();
    be.synchronize().unwrap();
    let tn = t.elapsed().as_secs_f64() * 1e3;
    // ABBA timing of the shuffle kernel vs the SLM twin (same launch shape).
    let ab = |name: &str| -> f64 {
        let t = std::time::Instant::now();
        be.launch_wg(
            name,
            &[
                KernelArg::Ptr(d_y5),
                KernelArg::Ptr(d_s5),
                KernelArg::Ptr(d_h5),
                KernelArg::Ptr(d_dec),
                KernelArg::Ptr(d_beta),
                u32(s_dim),
                u32(hk),
                u32(hv),
                u32(m),
                u32(stride),
            ],
            [hv as u32, 1, 1],
            512,
        )
        .unwrap();
        be.synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e3
    };
    let mut y3 = vec![0f32; n];
    let mut y5 = vec![0f32; n];
    let mut st3 = vec![0f32; state0.len()];
    let mut st5 = vec![0f32; state0.len()];
    be.copy_d2h(y3.as_mut_ptr() as *mut u8, d_y3, bytes).unwrap();
    be.copy_d2h(y5.as_mut_ptr() as *mut u8, d_y5, bytes).unwrap();
    be.copy_d2h(st3.as_mut_ptr() as *mut u8, d_s3, sb).unwrap();
    be.copy_d2h(st5.as_mut_ptr() as *mut u8, d_s5, sb).unwrap();
    be.synchronize().unwrap();
    // ABBA timing after the outputs are copied out (both kernels mutate
    // d_h5 in place via the preceding qk_norm, so re-running keeps the same
    // work per launch).
    let (mut ta, mut tb) = (0f64, 0f64);
    for r in 0..4 {
        if r % 2 == 0 {
            ta += ab("hm_gdn_step5_mt");
            tb += ab("hm_gdn_step5_slm_mt");
        } else {
            tb += ab("hm_gdn_step5_slm_mt");
            ta += ab("hm_gdn_step5_mt");
        }
    }
    println!("AB recur: shuffle {:.2} ms vs slm {:.2} ms", ta / 4.0, tb / 4.0);
    // Split-column twin (2 WGs per head, 8 columns each): same per-column
    // arithmetic, twice the work-groups.
    let ab_split = |nsplit: u32| -> f64 {
        let t = std::time::Instant::now();
        be.launch_wg(
            "hm_gdn_step5_split_mt",
            &[
                KernelArg::Ptr(d_y5),
                KernelArg::Ptr(d_s5),
                KernelArg::Ptr(d_h5),
                KernelArg::Ptr(d_dec),
                KernelArg::Ptr(d_beta),
                u32(s_dim),
                u32(hk),
                u32(hv),
                u32(m),
                u32(stride),
                KernelArg::U32(nsplit),
            ],
            [hv as u32 * nsplit, 1, 1],
            512 / nsplit,
        )
        .unwrap();
        be.synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e3
    };
    for ns in [2u32, 4u32] {
        let mut ts = 0f64;
        let mut tb2 = 0f64;
        for r in 0..4 {
            if r % 2 == 0 {
                tb2 += ab("hm_gdn_step5_mt");
                ts += ab_split(ns);
            } else {
                ts += ab_split(ns);
                tb2 += ab("hm_gdn_step5_mt");
            }
        }
        println!("AB split ns={ns}: split {:.2} ms vs single {:.2} ms", ts / 4.0, tb2 / 4.0);
    }
    // Bitwise check: reset state, run split ns=2 into separate buffers.
    let d_s2 = alloc(&state0);
    let d_y2 = be.alloc_device(bytes).unwrap();
    let d_h2 = alloc(&h);
    be.launch_wg(
        "hm_gdn_qk_norm_mt",
        &[
            KernelArg::Ptr(d_h2),
            KernelArg::F32(eps),
            u32(qk),
            u32(hk),
            KernelArg::F32(q_scale),
            u32(m),
            u32(stride),
        ],
        [m as u32, 1, 1],
        16 * hk as u32,
    )
    .unwrap();
    be.synchronize().unwrap();
    be.launch_wg(
        "hm_gdn_step5_split_mt",
        &[
            KernelArg::Ptr(d_y2),
            KernelArg::Ptr(d_s2),
            KernelArg::Ptr(d_h2),
            KernelArg::Ptr(d_dec),
            KernelArg::Ptr(d_beta),
            u32(s_dim),
            u32(hk),
            u32(hv),
            u32(m),
            u32(stride),
            KernelArg::U32(2),
        ],
        [hv as u32 * 2, 1, 1],
        256,
    )
    .unwrap();
    be.synchronize().unwrap();
    be.launch_wg(
        "hm_gdn_out_norm_mt",
        &[
            KernelArg::Ptr(d_y2),
            KernelArg::Ptr(d_z),
            KernelArg::Ptr(d_norm),
            KernelArg::F32(eps),
            u32(s_dim),
            u32(hv),
            u32(m),
            u32(stride),
        ],
        [m as u32, (hv / 32).max(1) as u32, 1],
        256,
    )
    .unwrap();
    be.synchronize().unwrap();
    let mut y2 = vec![0f32; n];
    let mut st2 = vec![0f32; state0.len()];
    be.copy_d2h(y2.as_mut_ptr() as *mut u8, d_y2, bytes).unwrap();
    be.copy_d2h(st2.as_mut_ptr() as *mut u8, d_s2, sb).unwrap();
    be.synchronize().unwrap();
    let nbit_y2 = y5.iter().zip(&y2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let nbit_s2 = st5.iter().zip(&st2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("split ns=2 vs single: y differs {nbit_y2}, state differs {nbit_s2}");

    // f64 CPU reference
    let mut yr = vec![0f64; n];
    let mut str_ = state0.iter().map(|&x| x as f64).collect::<Vec<_>>();
    let mut qn = [0f64; 128];
    let mut kn = [0f64; 128];
    let mut o = [0f64; 128];
    let mut nv = vec![0f64; 128 * 128];
    for tok in 0..m {
        let ht = &h[tok * stride..(tok + 1) * stride];
        for head in 0..hv {
            let kh = head % hk;
            let sc = str_.chunks_exact_mut(128 * 128).nth(head).unwrap();
            let mut sq = 0f64;
            let mut sk = 0f64;
            for i in 0..128 {
                sq += (ht[kh * 128 + i] as f64).powi(2);
                sk += (ht[qk + kh * 128 + i] as f64).powi(2);
            }
            let invq = 1.0 / (sq + eps as f64).sqrt();
            let invk = 1.0 / (sk + eps as f64).sqrt();
            for i in 0..128 {
                qn[i] = ht[kh * 128 + i] as f64 * invq * q_scale as f64;
                kn[i] = ht[qk + kh * 128 + i] as f64 * invk;
            }
            let dec_h = dec[tok * stride + head] as f64;
            let beta_h = beta[tok * stride + head] as f64;
            let mut so = 0f64;
            for j in 0..128 {
                let mut s = 0f64;
                for i in 0..128 {
                    s += sc[i * 128 + j] * dec_h * kn[i];
                }
                let d = (ht[2 * qk + head * 128 + j] as f64 - s) * beta_h;
                let mut oo = 0f64;
                for i in 0..128 {
                    let v = sc[i * 128 + j] * dec_h + kn[i] * d;
                    nv[i * 128 + j] = v;
                    oo += v * qn[i];
                }
                o[j] = oo;
                so += oo * oo;
            }
            sc.copy_from_slice(&nv);
            let inv = 1.0 / (so / 128.0 + eps as f64).sqrt();
            for j in 0..128 {
                let zz = 1.0 / (1.0 + (-(z[tok * stride + head * 128 + j] as f64)).exp());
                yr[tok * stride + head * 128 + j] = o[j] * inv * norm[j] as f64 * zz;
            }
        }
    }
    let idx: Vec<usize> = (0..m)
        .flat_map(|t| (0..hv).flat_map(move |hd| (0..128).map(move |j| t * stride + hd * 128 + j)))
        .collect();
    let pick = |v: &[f32]| -> Vec<f32> { idx.iter().map(|&i| v[i]).collect() };
    let y3o = pick(&y3);
    let y5o = pick(&y5);
    let yr_o: Vec<f32> = idx.iter().map(|&i| round_bf16(yr[i] as f32)).collect();
    let srv: Vec<f32> = str_.iter().map(|&x| x as f32).collect();
    let ymax = yr_o.iter().fold(0f32, |a, &x| a.max(x.abs()));
    let smax = srv.iter().fold(0f32, |a, &x| a.max(x.abs()));
    let nbit_y = y3o.iter().zip(&y5o).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let nbit_s = st3.iter().zip(&st5).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!(
        "tokens={m} heads={hv} |y|max={ymax:.3} |state|max={smax:.3}",
    );
    println!(
        "y    : step3 vs f64 {:.3e}  step5 vs f64 {:.3e}  step5 vs step3 max_abs {:.3e}, bitwise differs {nbit_y}/{}",
        max_abs(&y3o, &yr_o),
        max_abs(&y5o, &yr_o),
        max_abs(&y3o, &y5o),
        idx.len()
    );
    println!(
        "state: step3 vs f64 {:.3e}  step5 vs f64 {:.3e}  step5 vs step3 max_abs {:.3e}, bitwise differs {nbit_s}/{}",
        max_abs(&st3, &srv),
        max_abs(&st5, &srv),
        max_abs(&st3, &st5),
        st3.len()
    );
    println!(
        "time : step3 {t3:.2} ms ({:.2} us/token) | step5: norm {tp:.2} + recur {tr:.2} ({:.2} us/token) + out {tn:.2} = {:.2} ms",
        t3 / m as f64 * 1e3,
        tr / m as f64 * 1e3,
        tp + tr + tn
    );
    if std::env::var("GDN_DBG").is_ok() {
        // head 0: max |st3 - st5| per row group (32 rows) x column group (4 columns)
        for rg in 0..4 {
            let line = (0..32)
                .map(|cg| {
                    (rg * 32..rg * 32 + 32)
                        .map(|i| (cg * 4..cg * 4 + 4).map(|j| (st3[i * 128 + j] - st5[i * 128 + j]).abs()).fold(0f32, f32::max))
                        .fold(0f32, f32::max)
                })
                .fold(0f32, f32::max);
            let per_col = (0..4)
                .map(|c| (rg * 32..rg * 32 + 32).map(|i| (st3[i * 128 + c] - st5[i * 128 + c]).abs()).fold(0f32, f32::max))
                .collect::<Vec<_>>();
            println!("row group {rg}: max diff {line:.3e}; columns 0..4: {per_col:?}");
        }
        let bad = (0..128).filter(|&j| (0..128).any(|i| (st3[i * 128 + j] - st5[i * 128 + j]).abs() > 1e-6)).count();
        println!("columns with any differing entry: {bad}/128");
        // first token, head 0: y3 vs y5 for j = 0..8
        println!("tok0 y3: {:?}", &y3[0..8]);
        println!("tok0 y5: {:?}", &y5[0..8]);
    }
    println!("{}", if nbit_y == 0 && nbit_s == 0 { "BITWISE PASS" } else { "FAIL" });
}
