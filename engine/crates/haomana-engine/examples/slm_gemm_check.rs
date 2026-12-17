//! Numerical check for the SLM-tiled XMX dense GEMM kernels (Q5_K / Q8_0).
//! Compares against a bf16-simulated CPU reference (same rounding the kernel
//! applies to inputs and dequantised weights).
use haomana_engine::weight::{round_bf16, Weight};
use haomana_gguf::Gguf;
use haomana_kernels::KernelBackend;
use haomana_kernels_l0::{KernelArg, L0Backend};

fn main() {
    let g = Gguf::open("../strata/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf").unwrap();
    let be = L0Backend::new().unwrap();
    let m = 18usize;
    for (name, kernel, ty) in [
        ("blk.0.attn_gate.weight", "xmx_tile_q5k", 13u32),
        ("blk.0.ssm_out.weight", "xmx_tile_q8", 8u32),
        ("blk.0.hc_ffn_up.weight", "xmx_tile_q6k", 14u32),
    ] {
        let w = Weight::new(&g, name).unwrap();
        let (k, n) = (w.ne0, w.nrows);
        assert_eq!(w.ty, ty, "{name} type");
        let wbytes = w.rows_bytes(0, n).to_vec();
        let wf = w.dequant_all().unwrap();
        let mut xs = vec![0f32; m * k];
        for (i, v) in xs.iter_mut().enumerate() {
            *v = ((i as f32) * 0.0137).sin() * 0.5;
        }
        // bf16 inputs (kernel converts x to bf16 before DPAS)
        let xbf: Vec<f32> = xs.iter().map(|&v| round_bf16(v)).collect();
        let mut wbf = wf.clone();
        for v in wbf.iter_mut() {
            *v = round_bf16(*v);
        }
        // reference y[m][n]
        let mut yref = vec![0f32; m * n];
        for r in 0..m {
            let xr = &xbf[r * k..(r + 1) * k];
            for c in 0..n {
                let wr = &wbf[c * k..(c + 1) * k];
                let mut s = 0f32;
                for i in 0..k {
                    s += xr[i] * wr[i];
                }
                yref[r * n + c] = s;
            }
        }
        let dx = be.alloc_device(m * k * 4).unwrap();
        let mut wp = vec![0u8; 64];
        wp.extend_from_slice(&wbytes);
        wp.extend_from_slice(&[0u8; 64]);
        let dw_raw = be.alloc_device(wp.len()).unwrap();
        let dw = dw_raw + 64;
        let dy = be.alloc_device(m * n * 4).unwrap();
        be.copy_h2d(dx, xs.as_ptr() as *const u8, m * k * 4).unwrap();
        be.copy_h2d(dw_raw, wp.as_ptr(), wp.len()).unwrap();
        let grid = ((n / 256) * m.div_ceil(64)) as u32;
        be.launch_wg(
            kernel,
            &[
                KernelArg::Ptr(dx),
                KernelArg::Ptr(dw),
                KernelArg::Ptr(dy),
                KernelArg::I32(m as i32),
                KernelArg::I32(n as i32),
                KernelArg::I32(k as i32),
                KernelArg::I32(k as i32),
                KernelArg::I32(n as i32),
                KernelArg::I32(0),
                KernelArg::F32(0.0),
            ],
            [grid, 1, 1],
            32,
        )
        .unwrap();
        be.synchronize().unwrap();
        let mut got = vec![0f32; m * n];
        be.copy_d2h(got.as_mut_ptr() as *mut u8, dy, m * n * 4).unwrap();
        let mut max_abs = 0f32;
        let mut l2 = 0f64;
        let mut r2 = 0f64;
        let mut worst = (0usize, 0usize);
        for r in 0..m {
            for c in 0..n {
                let d = (got[r * n + c] - yref[r * n + c]).abs();
                if d > max_abs {
                    max_abs = d;
                    worst = (r, c);
                }
                l2 += (d as f64) * (d as f64);
                r2 += (yref[r * n + c] as f64).powi(2);
            }
        }
        eprintln!(
            "[slm-check] {name} {kernel} M={m} N={n} K={k}: max_abs={max_abs:.3e} (at {worst:?}) rel_l2={:.3e} sample got={:.5} ref={:.5}",
            (l2 / r2.max(1e-30)).sqrt(),
            got[worst.0 * n + worst.1],
            yref[worst.0 * n + worst.1]
        );
    }
}
