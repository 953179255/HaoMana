//! GEMV micro-benchmark (P1): compares v1 vs v2 kernels on real GGUF weight
//! slices from the trunk model. Prints median ms, effective bandwidth (GB/s)
//! and rel_l2 against the CPU reference for each fixed shape.
//!
//!   gemv_bench [--model path.gguf] [--iters 20] [--v1-only] [--v2-only]

use haomana_engine::weight::{round_bf16, Weight};
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};
use std::time::Instant;

fn kernel_for(ty: u32, v2: bool) -> &'static str {
    match (ty, v2) {
        (30, false) => "hm_gemv_bf16",
        (8, false) => "hm_gemv_q8_0",
        (12, false) => "hm_gemv_q4_k",
        (13, false) => "hm_gemv_q5_k",
        (14, false) => "hm_gemv_q6_k",
        (23, false) => "hm_gemv_iq4_xs",
        (30, true) => "hm_gemv_bf16_v2",
        (8, true) => "hm_gemv_q8_0_v2",
        (12, true) => "hm_gemv_q4_k_v2",
        (13, true) => "hm_gemv_q5_k_v2",
        (14, true) => "hm_gemv_q6_k_v2",
        (23, true) => "hm_gemv_iq4_xs_v2",
        (other, _) => panic!("no kernel for type {other}"),
    }
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn v2_grid(n: usize) -> u32 {
    let n = n as u32;
    n.div_ceil(8).max(1).min(n.div_ceil(32).max(144))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model = "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".to_string();
    let mut iters = 20usize;
    let mut v1_only = false;
    let mut v2_only = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model = args[i].clone(); }
            "--iters" => { i += 1; iters = args[i].parse().unwrap(); }
            "--v1-only" => v1_only = true,
            "--v2-only" => v2_only = true,
            other => { eprintln!("unknown arg {other}"); std::process::exit(2); }
        }
        i += 1;
    }
    let g = Gguf::open(&model).expect("open gguf");
    let be = L0Backend::new().expect("init L0");

    // (label, tensor, row range, flags)
    let cases: Vec<(&str, &str, Option<(usize, usize)>, u32)> = vec![
        ("Q6_K head 248320x2048", "output.weight", None, 0),
        ("Q5_K gdn_qkv 8192x2048", "blk.0.attn_qkv.weight", None, 0),
        ("Q8_0 256x8192", "blk.0.hc_attn_down.weight", None, 0),
        ("Q8_0 8192x256", "output_hc_up.weight", None, 0),
        ("Q8_0 q_proj 8192x2048", "blk.3.attn_q.weight", None, 0),
        ("BF16 512x2048", "blk.3.indexer.q_proj.weight", None, 0),
        ("IQ4_XS expert 512x2048", "blk.0.ffn_gate_exps.weight", Some((0, 512)), 0),
        ("Q4_K expert 2048x512", "blk.0.ffn_down_exps.weight", Some((0, 2048)), 0),
        ("small N=4 Q8_0 4x8192", "blk.0.hc_attn_inject.weight", None, 0),
        ("small N=32 Q8_0 32x2048", "blk.0.ssm_alpha.weight", None, 0),
        ("small N=256 Q6_K 256x8192", "blk.0.hc_attn_up.weight", None, 0),
    ];

    println!(
        "{:<28} {:>5} {:>5} {:>6} {:>8} {:>9} {:>9} {:>10} {:>9} {:>9}",
        "shape", "n", "k", "ty", "mb", "v1_ms", "v1_GBs", "v2_ms", "v2_GBs", "rel_l2"
    );
    for (label, name, rows, flags) in cases {
        let full = Weight::new(&g, name).expect("weight");
        let w = match rows {
            Some((s, c)) => full.rows(s, c),
            None => full,
        };
        let k = w.ne0;
        let n = w.nrows;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut x = vec![0f32; k];
        for v in x.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 1.0;
        }
        let cpu = w.gemv_vec(&x).expect("cpu gemv");
        let bytes = (w.row_bytes * n) as f64;

        let dev_w = be.alloc_device(w.row_bytes * n).expect("alloc w");
        let dev_x = be.alloc_device(k * 4).expect("alloc x");
        let dev_y = be.alloc_device(n * 4).expect("alloc y");
        be.copy_h2d(dev_w, w.rows_bytes(0, n).as_ptr(), w.row_bytes * n).expect("h2d w");
        be.copy_h2d(dev_x, x.as_ptr() as *const u8, k * 4).expect("h2d x");

        let mut run = |v2: bool, iters: usize| -> (f64, Vec<f32>) {
            let kname = kernel_for(w.ty, v2);
            let launch = || {
                if v2 {
                    be.launch_wg(
                        kname,
                        &[
                            KernelArg::Ptr(dev_y),
                            KernelArg::Ptr(dev_x),
                            KernelArg::Ptr(dev_w),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(k as u32),
                            KernelArg::U32(flags),
                        ],
                        [v2_grid(n), 1, 1],
                        256,
                    )
                    .expect("launch v2");
                } else {
                    be.launch(
                        kname,
                        &[
                            KernelArg::Ptr(dev_y),
                            KernelArg::Ptr(dev_x),
                            KernelArg::Ptr(dev_w),
                            KernelArg::U32(n as u32),
                            KernelArg::U32(k as u32),
                        ],
                        [n as u32, 1, 1],
                    )
                    .expect("launch v1");
                }
            };
            for _ in 0..3 {
                launch();
                be.synchronize().expect("sync");
            }
            let mut ts = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t = Instant::now();
                launch();
                be.synchronize().expect("sync");
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let mut out = vec![0f32; n];
            be.copy_d2h(out.as_mut_ptr() as *mut u8, dev_y, n * 4).expect("d2h");
            (median(&mut ts), out)
        };

        let (mut v1_ms, mut v1_gbs) = (f64::NAN, f64::NAN);
        let (mut v2_ms, mut v2_gbs) = (f64::NAN, f64::NAN);
        let mut rel = f64::NAN;
        if !v2_only {
            let (ms, out) = run(false, iters);
            v1_ms = ms;
            v1_gbs = bytes / 1e9 / (ms / 1e3);
            let _ = out;
        }
        if !v1_only {
            let (ms, out) = run(true, iters);
            v2_ms = ms;
            v2_gbs = bytes / 1e9 / (ms / 1e3);
            let mut err = 0f64;
            let mut refn = 0f64;
            for j in 0..n {
                let d = (out[j] - cpu[j]) as f64;
                err += d * d;
                refn += (cpu[j] as f64) * (cpu[j] as f64);
            }
            rel = (err / refn.max(1e-30)).sqrt();
            if flags & 1 != 0 {
                let mut err2 = 0f64;
                let mut refn2 = 0f64;
                for j in 0..n {
                    let r = round_bf16(cpu[j]);
                    let d = (out[j] - r) as f64;
                    err2 += d * d;
                    refn2 += (r as f64) * (r as f64);
                }
                rel = (err2 / refn2.max(1e-30)).sqrt();
            }
        }
        println!(
            "{:<28} {:>5} {:>5} {:>6} {:>8.1} {:>9.3} {:>9.1} {:>10.3} {:>9.1} {:>9.2e}",
            label,
            n,
            k,
            w.ty,
            bytes / 1e6,
            v1_ms,
            v1_gbs,
            v2_ms,
            v2_gbs,
            rel
        );
        let _ = be.free(dev_w);
        let _ = be.free(dev_x);
        let _ = be.free(dev_y);
    }

    // flags bit0 (bf16 output rounding) check on a small slice of the head
    {
        let full = Weight::new(&g, "blk.0.hc_attn_up.weight").expect("weight");
        let w = full.rows(0, 256);
        let k = w.ne0;
        let n = w.nrows;
        let mut x = vec![0f32; k];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.013).sin();
        }
        let cpu = w.gemv_vec(&x).expect("cpu");
        let dev_w = be.alloc_device(w.row_bytes * n).unwrap();
        let dev_x = be.alloc_device(k * 4).unwrap();
        let dev_y = be.alloc_device(n * 4).unwrap();
        be.copy_h2d(dev_w, w.rows_bytes(0, n).as_ptr(), w.row_bytes * n).unwrap();
        be.copy_h2d(dev_x, x.as_ptr() as *const u8, k * 4).unwrap();
        be.launch_wg(
            kernel_for(w.ty, true),
            &[
                KernelArg::Ptr(dev_y),
                KernelArg::Ptr(dev_x),
                KernelArg::Ptr(dev_w),
                KernelArg::U32(n as u32),
                KernelArg::U32(k as u32),
                KernelArg::U32(1),
            ],
            [v2_grid(n), 1, 1],
            256,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut out = vec![0f32; n];
        be.copy_d2h(out.as_mut_ptr() as *mut u8, dev_y, n * 4).unwrap();
        let mut bad = 0usize;
        for j in 0..n {
            if out[j] != round_bf16(cpu[j]) {
                bad += 1;
            }
        }
        println!("[flags=1 bf16-round] mismatches {bad}/{n} -> {}", if bad == 0 { "PASS" } else { "FAIL" });
        let _ = be.free(dev_w);
        let _ = be.free(dev_x);
        let _ = be.free(dev_y);
    }
}
