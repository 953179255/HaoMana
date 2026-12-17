//! Numerical check of the GPU quantised GEMV kernels against the CPU reference.
//!
//! For every weight format used by Qwen4-35B-A3B (Q8_0, Q4_K, Q5_K, Q6_K,
//! IQ4_XS, BF16) this loads a real tensor (or expert slice) from the GGUF,
//! runs `Weight::gemv` on the host and the matching Level Zero AOT kernel on
//! the GPU with the same f32 activation vector, and compares the outputs.

use haomana_engine::weight::Weight;
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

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

fn v2_grid(n: usize) -> u32 {
    let n = n as u32;
    n.div_ceil(8).max(1).min(n.div_ceil(32).max(144))
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf".to_string());
    let g = Gguf::open(&path).expect("open gguf");
    let be = L0Backend::new().expect("init L0");
    println!("[check] device {:?}", be.device_info().map(|i| i.name));

    // (tensor name, optional row range (start,count), label)
    let cases: Vec<(&str, Option<(usize, usize)>, &str)> = vec![
        ("blk.3.attn_q.weight", None, "Q8_0 2048->8192"),
        ("blk.0.ssm_out.weight", None, "Q8_0 4096->2048"),
        ("blk.0.ffn_down_exps.weight", Some((5 * 2048, 2048)), "Q4_K expert 128->2048"),
        ("blk.0.attn_qkv.weight", None, "Q5_K 2048->8192"),
        ("blk.0.hc_attn_up.weight", None, "Q6_K 256->8192"),
        ("output.weight", Some((0, 256)), "Q6_K 2048->256"),
        ("blk.0.ffn_gate_exps.weight", Some((3 * 512, 512)), "IQ4_XS expert 2048->512"),
        ("blk.3.indexer.q_proj.weight", None, "BF16 2048->512"),
    ];

    let mut all_ok = true;
    for (name, rows, label) in cases {
        let full = Weight::new(&g, name).expect("weight");
        let w = match rows {
            Some((start, count)) => full.rows(start, count),
            None => full,
        };
        let k = w.ne0;
        let n = w.nrows;
        let v2 = std::env::var("HAOMANA_GEMV_V1").is_err();

        // deterministic pseudo-random activation vector in [-0.5, 0.5]
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut x = vec![0f32; k];
        for v in x.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 1.0;
        }
        let cpu = w.gemv_vec(&x).expect("cpu gemv");

        let bytes = w.row_bytes * n;
        let src = w.rows_bytes(0, n);
        let dev_w = be.alloc_device(bytes).expect("alloc w");
        let dev_x = be.alloc_device(k * 4).expect("alloc x");
        let dev_y = be.alloc_device(n * 4).expect("alloc y");
        be.copy_h2d(dev_w, src.as_ptr(), bytes).expect("h2d w");
        be.copy_h2d(dev_x, x.as_ptr() as *const u8, k * 4).expect("h2d x");
        for pass in 0..2 {
            let v = if pass == 0 { !v2 } else { v2 };
            let kname = kernel_for(w.ty, v);
            if v {
                be.launch_wg(
                    kname,
                    &[
                        KernelArg::Ptr(dev_y),
                        KernelArg::Ptr(dev_x),
                        KernelArg::Ptr(dev_w),
                        KernelArg::U32(n as u32),
                        KernelArg::U32(k as u32),
                        KernelArg::U32(0),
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
                .expect("launch");
            }
            be.synchronize().expect("sync");
            let mut gpu = vec![0f32; n];
            be.copy_d2h(gpu.as_mut_ptr() as *mut u8, dev_y, n * 4).expect("d2h y");

            let mut max_abs = 0f32;
            let mut err_sq = 0f64;
            let mut ref_sq = 0f64;
            for i in 0..n {
                let d = (gpu[i] - cpu[i]).abs();
                max_abs = max_abs.max(d);
                err_sq += (d as f64) * (d as f64);
                ref_sq += (cpu[i] as f64) * (cpu[i] as f64);
            }
            let rel = (err_sq / ref_sq.max(1e-30)).sqrt();
            let ok = rel < 1e-5 && max_abs < 1e-2;
            if !ok {
                let mut shown = 0;
                for i in 0..n {
                    if (gpu[i] - cpu[i]).abs() > 1e-3 && shown < 12 {
                        println!("[check]   row {i}: gpu={} cpu={}", gpu[i], cpu[i]);
                        shown += 1;
                    }
                }
            }
            all_ok &= ok;
            println!(
                "[check] {:22} {:24} n={:5} k={:4} max_abs={:.3e} rel_l2={:.3e} -> {}",
                kname, label, n, k, max_abs, rel, if ok { "PASS" } else { "FAIL" }
            );
        }
        let _ = be.free(dev_w);
        let _ = be.free(dev_x);
        let _ = be.free(dev_y);
    }
    println!("[check] RESULT: {}", if all_ok { "PASS" } else { "FAIL" });
    if !all_ok {
        std::process::exit(1);
    }
}
