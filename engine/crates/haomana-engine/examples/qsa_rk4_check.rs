//! rk4v4 sparse QSA attention: numeric check and timing of the ESIMD DPAS kernel
//! `xmx_qsa_sparse_rk4` against the OpenCL rk4 kernel
//! (`hm_qsa_attn_v2_rk4_sel_grp8b`) and an exact f64 reference, on random
//! packed rk4v4 K/V with block-selected ids (same geometry as qsa_sel_bench).
//!
//! Usage: qsa_rk4_check [pos0] [m] [width] [iters] [check_tokens]
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

const LEVELS: [f32; 8] = [0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326];

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127;
    let mant = b & 0x7fffff;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -14 {
        return sign; // scales here are far from subnormals
    }
    let mut e = (exp + 15) as u32;
    let mut m = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
        }
    }
    sign | ((e << 10) | m) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        sign | (mant as f32 * (1.0 / (1u64 << 24) as f32)).to_bits()
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if ((b >> 23) & 0xff) == 0xff {
        return (b >> 16) as u16;
    }
    let r = 0x7fffu32.wrapping_add((b >> 16) & 1);
    ((b + r) >> 16) as u16
}

/// Size of one bf16 ulp at the magnitude of `x`.
fn bf16_ulp(x: f32) -> f32 {
    let e = ((x.to_bits() >> 23) & 0xff) as i32 - 7;
    if e <= 0 {
        f32::from_bits(1)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// bf16 ULP distance between two bf16-valued floats.
fn ulp(a: f32, b: f32) -> u32 {
    let (x, y) = (bf16_bits(a) as i64, bf16_bits(b) as i64);
    let (x, y) = (if x < 0 { -32768 - x } else { x }, if y < 0 { -32768 - y } else { y });
    (x - y).unsigned_abs() as u32
}

fn main() {
    let be = L0Backend::new().unwrap();
    let argv: Vec<String> = std::env::args().collect();
    let pos0: usize = argv.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let m: usize = argv.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let width: usize = argv.get(3).and_then(|s| s.parse().ok()).unwrap_or(2051);
    let iters: usize = argv.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
    let ncheck: usize = argv.get(5).and_then(|s| s.parse().ok()).unwrap_or(6);
    let (nh, nkv, hd) = (16usize, 2usize, 256usize);
    let group = nh / nkv;
    let max_ctx = pos0 + m + 64;
    let stride = 8192usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u32 << 24) as f32
    };
    let qn: Vec<f32> = (0..m * stride).map(|_| rnd() * 2.0 - 1.0).collect();
    let q_full: Vec<f32> = (0..m * stride).map(|_| rnd() * 2.0 - 1.0).collect();
    let k_q: Vec<u8> = (0..max_ctx * nkv * 128).map(|_| (rnd() * 256.0) as u8).collect();
    let v_q: Vec<u8> = (0..max_ctx * nkv * 128).map(|_| (rnd() * 256.0) as u8).collect();
    let unit = std::env::var_os("QSA_RK4_UNIT_SCALES").is_some();
    let kfix: Option<f32> = std::env::var("QSA_RK4_CONST_KSCALE").ok().and_then(|v| v.parse().ok());
    let mut sk = |lo: f32, hi: f32| if unit { f32_to_f16(1.0) } else { f32_to_f16(lo + rnd() * (hi - lo)) };
    let mut skk = |lo: f32, hi: f32| kfix.map(f32_to_f16).unwrap_or_else(|| sk(lo, hi));
    let k_s: Vec<u16> = (0..max_ctx * nkv * 4).map(|_| skk(0.5, 2.0)).collect();
    let v_s: Vec<u16> = (0..max_ctx * nkv * 8).map(|_| sk(0.25, 1.0)).collect();
    // block-selected ids: 4-cell blocks evenly spread, sorted (like qsa_select_cells)
    let mut ids: Vec<u32> = Vec::with_capacity(m * width);
    for b in 0..m {
        let n_kv = pos0 + b + 1;
        let n_sel = n_kv.min(width);
        let nb = n_sel / 4;
        let mut v: Vec<u32> = (0..nb).map(|i| ((i as u64 * (n_kv as u64 / 4)) / nb as u64) as u32 * 4).collect();
        v.sort_unstable();
        let mut out = Vec::new();
        'o: for blk in v {
            for k in 0..4u32 {
                if out.len() == n_sel {
                    break 'o;
                }
                out.push(blk + k);
            }
        }
        while out.len() < width {
            out.push((n_kv - 1) as u32);
        }
        ids.extend_from_slice(&out);
    }
    let alloc = |p: *const u8, n: usize| {
        let d = be.alloc_device(n).unwrap();
        be.copy_h2d(d, p, n).unwrap();
        d
    };
    let d_qn = alloc(qn.as_ptr() as *const u8, qn.len() * 4);
    let d_qf = alloc(q_full.as_ptr() as *const u8, q_full.len() * 4);
    let d_kq = alloc(k_q.as_ptr(), k_q.len());
    let d_vq = alloc(v_q.as_ptr(), v_q.len());
    let d_ks = alloc(k_s.as_ptr() as *const u8, k_s.len() * 2);
    let d_vs = alloc(v_s.as_ptr() as *const u8, v_s.len() * 2);
    let d_ids = alloc(ids.as_ptr() as *const u8, ids.len() * 4);
    // decode LUT of the ESIMD kernel: 256 K entries, 256 V entries (two fp16 each)
    let lut: Vec<u32> = (0..512)
        .map(|v| {
            let byte = v & 0xff;
            let (lo, hi) = (byte & 15, byte >> 4);
            if v < 256 {
                let lv = |c: usize| if c & 8 != 0 { -LEVELS[c & 7] } else { LEVELS[c & 7] };
                (f32_to_f16(lv(lo)) as u32) | ((f32_to_f16(lv(hi)) as u32) << 16)
            } else {
                (f32_to_f16(lo as f32 - 7.0) as u32) | ((f32_to_f16(hi as f32 - 7.0) as u32) << 16)
            }
        })
        .collect();
    let d_lut = alloc(lut.as_ptr() as *const u8, lut.len() * 4);
    let d_ref = be.alloc_device(m * stride * 4).unwrap();
    let d_x = be.alloc_device(m * stride * 4).unwrap();
    be.synchronize().unwrap();
    let args = |out: u64| {
        vec![
            KernelArg::Ptr(out),
            KernelArg::Ptr(d_ids),
            KernelArg::Ptr(d_qn),
            KernelArg::Ptr(d_qf),
            KernelArg::Ptr(d_kq),
            KernelArg::Ptr(d_ks),
            KernelArg::Ptr(d_vq),
            KernelArg::Ptr(d_vs),
            KernelArg::U32(pos0 as u32),
            KernelArg::U32(nkv as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32(group as u32),
            KernelArg::U32(width as u32),
            KernelArg::F32(scale),
            KernelArg::U32(stride as u32),
        ]
    };
    let run_ref = || {
        be.launch_wg("hm_qsa_attn_v2_rk4_sel_grp8b", &args(d_ref), [nkv as u32, m as u32, 1], 256).unwrap();
    };
    let run_x = || {
        let mut a = args(d_x);
        a.push(KernelArg::Ptr(d_lut));
        be.launch_wg("xmx_qsa_sparse_rk4", &a, [(nkv * m) as u32, 1, 1], 32).unwrap();
    };
    run_ref();
    run_x();
    be.synchronize().unwrap();
    let mut r = vec![0u8; m * stride * 4];
    let mut x = vec![0u8; m * stride * 4];
    be.copy_d2h(r.as_mut_ptr(), d_ref, r.len()).unwrap();
    be.copy_d2h(x.as_mut_ptr(), d_x, x.len()).unwrap();
    be.synchronize().unwrap();
    let rf: &[f32] = unsafe { std::slice::from_raw_parts(r.as_ptr() as *const f32, m * stride) };
    let xf: &[f32] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f32, m * stride) };

    // 1. kernel vs kernel over every (token, head, dim)
    let mut nval = 0usize;
    let mut diff = 0usize;
    let mut max_ulp = 0u32;
    let mut max_abs = 0f32;
    let mut big = 0usize;
    let mut worst: Vec<(f32, usize, usize, usize, f32, f32)> = Vec::new();
    for b in 0..m {
        for h in 0..nh {
            for d in 0..hd {
                let i = b * stride + h * hd + d;
                nval += 1;
                if rf[i].to_bits() != xf[i].to_bits() {
                    diff += 1;
                    max_ulp = max_ulp.max(ulp(rf[i], xf[i]));
                    let ad = (rf[i] - xf[i]).abs();
                    max_abs = max_abs.max(ad);
                    // more than 4 bf16 ulp at this magnitude: not rounding
                    let u = bf16_ulp(rf[i]).max(bf16_ulp(xf[i]));
                    if ad > 4.0 * u {
                        big += 1;
                        worst.push((ad, b, h, d, rf[i], xf[i]));
                    }
                }
            }
        }
    }
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    worst.truncate(12);
    println!("{big} values differ by more than ~2 bf16 ulp; worst (absdiff, token, head, dim, ref, xmx):");
    for w in &worst {
        println!("   {:.4}  tok {} head {} dim {}  ref={:.5} xmx={:.5}", w.0, w.1, w.2, w.3, w.4, w.5);
    }
    println!("ESIMD vs OpenCL rk4 kernel: {diff}/{nval} bf16 values differ, max {max_ulp} ulp, max_abs {max_abs:e}");
    if std::env::var_os("QSA_RK4_DBG").is_some() {
        for (b, h) in [(0usize, 0usize), (1, 0), (1, 8), (2, 0), (39, 5)] {
            if b >= m {
                continue;
            }
            print!("tok {b} head {h}: ref");
            for d in 0..6 {
                print!(" {:9.4}", rf[b * stride + h * hd + d]);
            }
            print!(" | xmx");
            for d in 0..6 {
                let v = xf[b * stride + h * hd + d];
                if v.is_nan() { print!("      nan"); } else { print!(" {:9.4}", v); }
            }
            println!();
        }
    }

    // 2. each kernel vs an exact f64 reference on the first `ncheck` tokens
    // Optional second reference: Q and the K levels rounded to fp16 (as DPAS
    // needs), f64 math otherwise - isolates the kernel's input rounding.
    let f16ref = std::env::var_os("QSA_RK4_F16REF").is_some();
    let r16 = |x: f64| f16_to_f32(f32_to_f16(x as f32)) as f64;
    let kval = |cell: usize, d: usize, f16: bool| -> f64 {
        let byte = k_q[cell * 128 + (d >> 1)] as usize;
        let c = if d & 1 == 1 { byte >> 4 } else { byte & 15 };
        let lv = LEVELS[c & 7] as f64;
        let lv = if f16 { r16(lv) } else { lv };
        let s = f16_to_f32(k_s[cell * 4 + (d >> 6)]) as f64;
        (if c & 8 != 0 { -lv } else { lv }) * s
    };
    let vval = |cell: usize, d: usize| -> f64 {
        let byte = v_q[cell * 128 + (d >> 1)] as usize;
        let c = if d & 1 == 1 { byte >> 4 } else { byte & 15 };
        (c as f64 - 7.0) * f16_to_f32(v_s[cell * 8 + (d >> 5)]) as f64
    };
    // Full-precision attention for one (token, kv, head), gated and rounded to
    // bf16 like the kernels.
    let reference = |b: usize, kv: usize, h: usize, f16: bool| -> Vec<f64> {
        let n_sel = (pos0 + b + 1).min(width);
        let hh = kv * group + h;
        let q: Vec<f64> = (0..hd)
            .map(|d| {
                let v = qn[b * stride + hh * hd + d] as f64;
                if f16 { r16(v) } else { v }
            })
            .collect();
        let mut sc: Vec<f64> = Vec::with_capacity(n_sel);
        for t in 0..n_sel {
            let cell = ids[b * width + t] as usize * nkv + kv;
            sc.push((0..hd).map(|d| q[d] * kval(cell, d, f16)).sum::<f64>() * scale as f64);
        }
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = sc.iter().map(|s| (s - mx).exp()).sum();
        let mut out = vec![0f64; hd];
        for t in 0..n_sel {
            let cell = ids[b * width + t] as usize * nkv + kv;
            let p = (sc[t] - mx).exp() / sum;
            for d in 0..hd {
                out[d] += p * vval(cell, d);
            }
        }
        (0..hd)
            .map(|d| {
                let g = q_full[b * stride + hh * 2 * hd + hd + d] as f64;
                let e = f32::from_bits((bf16_bits((out[d] / (1.0 + (-g).exp())) as f32) as u32) << 16);
                e as f64
            })
            .collect()
    };
    let mut modes: Vec<(&str, bool)> = vec![("exact f64", false)];
    if f16ref {
        modes.push(("fp16-input f64", true));
    }
    for (mname, f16) in modes {
        let mut mism_ref = (0usize, 0u32, 0f32);
        let mut mism_x = (0usize, 0u32, 0f32);
        let mut nchk = 0usize;
        for b in 0..ncheck.min(m) {
            for kv in 0..nkv {
                for h in 0..group {
                    let hh = kv * group + h;
                    let reference_out = reference(b, kv, h, f16);
                    for d in 0..hd {
                        let i = b * stride + hh * hd + d;
                        nchk += 1;
                        let (ur, ux) = (ulp(rf[i], reference_out[d] as f32), ulp(xf[i], reference_out[d] as f32));
                        if ur != 0 {
                            mism_ref.0 += 1;
                            mism_ref.1 = mism_ref.1.max(ur);
                            mism_ref.2 = mism_ref.2.max((rf[i] as f64 - reference_out[d]).abs() as f32);
                        }
                        if ux != 0 {
                            mism_x.0 += 1;
                            mism_x.1 = mism_x.1.max(ux);
                            mism_x.2 = mism_x.2.max((xf[i] as f64 - reference_out[d]).abs() as f32);
                        }
                    }
                }
            }
        }
        println!(
            "vs {mname} reference ({nchk} values, {ncheck} tokens): OpenCL rk4 {} differ (max {} ulp, max_abs {:.2e}), ESIMD {} differ (max {} ulp, max_abs {:.2e})",
            mism_ref.0, mism_ref.1, mism_ref.2, mism_x.0, mism_x.1, mism_x.2
        );
    }

    // 3. timing
    for (name, f) in [("hm_qsa_attn_v2_rk4_sel_grp8b", &run_ref as &dyn Fn()), ("xmx_qsa_sparse_rk4", &run_x as &dyn Fn())] {
        f();
        be.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        be.synchronize().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let sel_tot: usize = (0..m).map(|b| (pos0 + b + 1).min(width)).sum();
        println!(
            "{name:<28} pos0={pos0} m={m} width={width}: {ms:.3} ms ({:.3} ms/tok, {:.1} GB/s packed K+V)",
            ms / m as f64,
            (sel_tot * nkv * 280) as f64 / (ms * 1e-3) / 1e9
        );
    }

    // 4. run-to-run determinism of both kernels against their first results
    //    (QSA_RK4_REP extra runs; catches SLM races, which are rare per group).
    let reps: usize = std::env::var("QSA_RK4_REP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let (mut dr, mut dx) = (0usize, 0usize);
    for _ in 0..reps {
        run_ref();
        run_x();
        be.synchronize().unwrap();
        let mut r2 = vec![0u8; m * stride * 4];
        let mut x2 = vec![0u8; m * stride * 4];
        be.copy_d2h(r2.as_mut_ptr(), d_ref, r2.len()).unwrap();
        be.copy_d2h(x2.as_mut_ptr(), d_x, x2.len()).unwrap();
        be.synchronize().unwrap();
        dr += r.chunks(4).zip(r2.chunks(4)).filter(|(a, b)| a != b).count();
        dx += x.chunks(4).zip(x2.chunks(4)).filter(|(a, b)| a != b).count();
    }
    println!("run-to-run ({reps} extra runs) differing values: OpenCL rk4 {dr}, ESIMD {dx}");
}
